"""Qwen visual grounding and review of first-frame annotations."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from urllib import request, parse, error

from PIL import Image

from drawing import draw, pixel_box, require, validate
from video_io import STEPS, sha


def encode_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf8")


def save_json(path, obj):
    with path.open("x", encoding="utf8") as fp:
        json.dump(obj, fp, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        fp.write("\n")


class Chat:
    """One JSON action per turn, with visual tool feedback in the next user message."""
    def __init__(self, base_url, settings, timeout=450, replay=None):
        url = parse.urlsplit(base_url)
        require(url.scheme in {"http", "https"} and url.hostname and not url.username
                and not url.password and not url.query and not url.fragment,
                "Use a plain OpenAI-compatible base URL without embedded credentials")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.settings = settings
        self.replay = replay
        self.client = request.build_opener(request.ProxyHandler({}))

    def ask(self, history, turn, visual=True, finish_format=None):
        settings = self.settings
        payload = {
            "model": settings["model"], "messages": history, "temperature": settings["temperature"],
            "max_tokens": settings["max_tokens"], "stream": False,
            "chat_template_kwargs": {"enable_thinking": settings["enable_thinking"]},
        }
        if visual:
            payload["response_format"] = finish_format or {"type": "json_object"}
        raw = encode_json(payload)
        request_hash = sha(raw)
        if self.replay:
            log = json.loads((Path(self.replay) / f"turn_{turn:02}.json").read_text(encoding="utf8"))
            require(log["request_sha256"] == request_hash, f"replay inputs changed at turn {turn}")
            return {k:log[k] for k in ("request_sha256","completion","finish_reason","usage",
                                      "served_model","request_id")}
        headers = {"Content-Type": "application/json"}
        token = os.environ.get("PRIMER_API_KEY")
        if token:
            headers["Authorization"] = "Bearer " + token
        req = request.Request(self.base_url + "/chat/completions", data=raw, headers=headers)
        try:
            with self.client.open(req, timeout=self.timeout) as reply:
                response = json.load(reply)
        except error.HTTPError as exc:
            err = exc.read(1024).decode("utf8", "replace")
            raise ValueError(f"HTTP {exc.code} from the annotation service: {err}") from exc
        choice = response["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        # Persist only final visible outputs and token accounting, never hidden thinking.
        if "</think>" in content:
            content = content.rsplit("</think>", 1)[1].strip()
        require("<think>" not in content, "model did not finish its visible answer")
        return {"request_sha256": request_hash, "completion": content,
                "finish_reason": choice.get("finish_reason"), "usage": response.get("usage"),
                "served_model": response.get("model"), "request_id": response.get("id")}


def text(value):
    return {"type": "text", "text": value}


def image(value):
    fp = io.BytesIO()
    value.save(fp, "PNG")
    raw = base64.b64encode(fp.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + raw}}


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f'duplicate JSON key {key!r}')
        obj[key] = value
    return obj


def unpack_action(content):
    data = content.strip()
    if data.startswith("```") and data.endswith("```"):
        data = data[3:-3].strip().removeprefix("json").strip()
    obj = json.loads(data, object_pairs_hook=unique_keys)
    require(isinstance(obj, dict) and obj.get("tool") in ("inspect_crop","draw_boxes","finish"),
            "expected one JSON action with tool, either inspect_crop, draw_boxes or finish")
    return obj


def checked_boxes(boxes, prompt):
    """Return all per-box problems together. Only the model can submit a correction."""
    require(isinstance(boxes, list) and len(boxes)<=22, 'expected a list with <=16 individuals and <=6 groups')
    problems = []
    for index, obj in enumerate(boxes):
        try:
            validate([obj], prompt)
        except ValueError as exc:
            problems.append(f'boxes[{index}] {exc}')
        if not isinstance(obj,dict):
            continue
        parts = [(f'boxes[{index}]',obj)]
        if isinstance(obj.get('textures'),list):
            parts += [(f'boxes[{index}].textures[{j}]',t)
                      for j,t in enumerate(obj['textures']) if isinstance(t,dict)]
        for key, part in parts:
            quote = part.get('prompt_evidence')
            if not isinstance(quote,str) or not quote.strip() or quote not in prompt:
                problems.append(f'{key}.prompt_evidence {str(quote)[:120]!r} needs a literal target quotation')
    require(not problems, '\n'.join(problems))
    validate(boxes,prompt)


def finish_schema(draw_turn, report):
    """Explicit target IDs are derived solely from the model's own most recent drawing."""
    def obj(properties):
        return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
    words = {'type':'string'}
    ids = {item['id']:words for item in report['skipped']}
    other = dict(type='array',items=words)
    if not ids and not report['accepted']:
        other['minItems']=1
    spec = obj(dict(tool=dict(type='string',enum=['finish']),
                    reviewed_draw_turn=dict(type='integer',enum=[draw_turn]),
                    explanation=words, omissions=obj(dict(skipped=obj(ids),other=other))))
    return dict(type='json_schema',json_schema=dict(name='primer_review',strict=True,schema=spec))


def validate_finish(action, last_turn, report):
    def words(value):
        return isinstance(value,str) and bool(value.strip())
    require(last_turn is not None and report is not None, 'draw and inspect a result before finishing')
    require(type(action.get('reviewed_draw_turn')) is int and action['reviewed_draw_turn']==last_turn,
            f'reviewed_draw_turn must be {last_turn} for the latest drawing')
    require(words(action.get('explanation')), 'finish requires a description of the visual checks')
    omissions = action.get('omissions')
    require(isinstance(omissions,dict) and set(omissions)=={'skipped','other'},
            'omissions must be an object with skipped (object) and other (array)')
    skipped, other = omissions['skipped'], omissions['other']
    expected = {s['id'] for s in report['skipped']}
    require(isinstance(skipped,dict) and set(skipped)==expected and all(map(words,skipped.values())),
            f'omissions.skipped needs one exact key with nonempty reason for each of {sorted(expected)!r}')
    require(isinstance(other,list) and all(map(words,other)), 'omissions.other must be an array of nonempty strings')
    require(bool(report['accepted'] or skipped or other), 'empty drawing needs a stated reason for omissions')
    require(set(action)=={'tool','reviewed_draw_turn','explanation','omissions'}, 'unexpected finish fields')


def reminder(turn, limit, crop_count, max_crops, last_turn, report, force_finish):
    hint = (f'Turn {turn}/{limit}. {limit-turn+1} turns and {max_crops-crop_count} successful crops left. '
            'Return one JSON action. ')
    if report is None:
        if turn==limit:
            return hint+'Only finish is legal now. No drawing was reviewed and the task cannot succeed.'
        if turn>=limit-1:
            return hint+'You must draw_boxes now to allow visual review on the final turn.'
        if turn>=3:
            return hint+('Submit draw_boxes now. Start with every box you can verify against frame 0, '
                         'copy each prompt_evidence verbatim and disclose any uncertain omissions in finish.')
        return hint+'No valid drawing yet. Submit draw_boxes before finish. Use literal evidence from the target.'
    ids = [s['id'] for s in report['skipped']]
    hint += (f'Latest draw was turn {last_turn}. Inspect the returned rectangles and actual cues using frame 0. '
             f'Use reviewed_draw_turn={last_turn}. Required exact omission keys for omissions.skipped are '
             +json.dumps(ids,ensure_ascii=False)+'. Give a separate reason for each. Put free text in omissions.other. ')
    if force_finish:
        return hint+'Submit the finish object now with visual checks and all omissions.'
    if turn>=limit-2:
        return hint+'Last chance to revise. Finish now if acceptable. Turn 7 requires finish with a valid drawing.'
    return hint+'Redraw only if needed. Otherwise finish after checking both previews.'


def run_agent(client, settings, system, tool_spec, imgs, prompt, folder, verify=False):
    """A single independent model trace. Verification replays saved responses and checks every request."""
    history = [{"role":"system","content":system}]
    feedback = [text("Original target prompt:\n"+prompt)]
    for frame in STEPS:
        feedback.extend([text(f"Draft frame {frame}"), image(imgs[frame])])
    feedback.append(text(tool_spec))
    last = last_boxes = last_turn = None
    crops = set()
    limit, max_crops = settings['max_turns'], settings['max_crops']
    require(limit==8 and max_crops==2,'unexpected tool limits')
    require(not verify or client.replay==folder, 'verification must replay this exact stored trace')
    finish_rejected = False

    def persist(name,obj):
        path = folder/name
        if verify:
            if encode_json(json.loads(path.read_text(encoding='utf8'))) != encode_json(obj):
                raise RuntimeError(f'trace differs from replay at {name}')
        else:
            save_json(path,obj)

    for turn in range(1,limit+1):
        report = last.report if last is not None else None
        force_finish = report is not None and (turn>=limit-1 or finish_rejected)
        fmt = finish_schema(last_turn, report) if force_finish else None
        hint = reminder(turn,limit,len(crops),max_crops,last_turn,report,force_finish)
        history.append({'role':'user','content':feedback+[text(hint)]})
        reply = client.ask(history,turn,visual=True,finish_format=fmt)
        reply['response_format'] = fmt or {'type':'json_object'}
        content = reply['completion']
        history.append({'role':'assistant','content':content or '{}'})
        tool = None
        finish_rejected = False
        try:
            require(reply['finish_reason']=='stop','Incomplete response. Use shorter descriptions.')
            action = unpack_action(content)
            tool = action['tool']
            if turn==limit or force_finish:
                require(tool=='finish', 'this turn is reserved for finish')
            if tool=='inspect_crop':
                require(set(action)=={'tool','bbox'},'inspect_crop takes only bbox')
                require(len(crops)<max_crops,'crop budget exhausted')
                box = pixel_box(action.get('bbox'))
                require(box not in crops,'duplicate crop')
                crop = imgs[0].crop(box)
                factor = min(4,960/max(crop.size))
                crop = crop.resize(tuple(round(n*factor) for n in crop.size),Image.Resampling.LANCZOS)
                if not verify:
                    crop.save(folder/f'turn_{turn:02}_crop.png')
                crops.add(box)
                feedback = [text(f'Frame 0 crop only. Full-image pixel bounds {box}. Use full-frame fractions.'),
                            image(crop)]
                reply['crop_pixels'] = box
            elif tool=='draw_boxes':
                require(set(action)=={'tool','boxes'},'draw_boxes takes only boxes')
                boxes = action.get('boxes')
                checked_boxes(boxes,prompt)
                drawing = draw(imgs[0],boxes,prompt,settings['marker'])
                if not verify:
                    drawing.diagnostic.save(folder/f'turn_{turn:02}_diagnostic.png')
                    drawing.actual.save(folder/f'turn_{turn:02}_actual.png')
                last,last_boxes,last_turn = drawing,boxes,turn
                reply['draw_report'] = drawing.report
                feedback = [text('draw_boxes report '+encode_json(drawing.report).decode('utf8')),
                            text('Diagnostic frame 0 rectangles'),image(drawing.diagnostic),
                            text('Actual cues on frame 0. Inspect both previews.'),image(drawing.actual)]
            else:
                require(last_turn is not None and last_turn<turn, 'draw and inspect a result before finishing')
                validate_finish(action,last_turn,report)
                final = dict(turns=turn, draw_turn=last_turn, successful_crops=len(crops), boxes=last_boxes,
                             review=action, draw_report=report, no_cues=not bool(report['accepted']))
                persist(f'turn_{turn:02}.json',reply)
                persist('annotation.json',final)
                return last,final
        except ValueError as exc:
            reply['rejected'] = str(exc)
            finish_rejected = tool=='finish' and last is not None
            feedback = [text(f'Rejected action. {exc}\nCorrect the listed errors in a new action. '
                             'No change to the most recent valid drawing.')]
            if tool=='draw_boxes':
                feedback.append(text('Copy prompt_evidence verbatim from this original target only.\n'+prompt))
            if finish_rejected:
                feedback.append(text('Use exactly {"tool":"finish","reviewed_draw_turn":'+str(last_turn)+
                                     ',"explanation":"visual checks","omissions":{"skipped":{},"other":[]}} '
                                     'with your own explanation, all required ID keys and other omissions.'))
        persist(f'turn_{turn:02}.json',reply)
    raise ValueError('grounding failed to finish within the turn budget')
