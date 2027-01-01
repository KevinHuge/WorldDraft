"""CPU-only tests, no real model requests. The mock is deliberately local and ephemeral."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

import agent
import primer
from drawing import W, H, draw, position
from video_io import ARMS, FPS, N, STEPS, digest, sha

SETTINGS = primer.load(primer.HERE / 'settings.json')
PROMPT = "One ball slides sideways. The stationary ball is deep blue with a cream stripe across its center."


def example():
    return dict(id='ball', description='Test-only sphere visible at frame 0 on the right',
                bbox=[718/W,181/H,762/W,224/H], rgb=[0,86,194], shape='ellipse',
                prompt_evidence='The stationary ball is deep blue',
                textures=[dict(kind='band', axis='vertical', start=.4, end=.6,
                               colors=[[255,255,230]], prompt_evidence='a cream stripe across its center')])


def source():
    img = Image.new("RGB", (W, H), (42, 42, 42))
    ImageDraw.Draw(img).ellipse((719,182,760,222), fill="gray")
    return img


def make_draft(base):
    """Create a small moving test scene entirely inside the temporary test folder."""
    folder = base / "B02" / "B02_P1_AN"
    folder.mkdir(parents=True)
    (folder.parent / "target_prompt.txt").write_text(PROMPT + "\n", encoding="utf8")
    video = folder / "B02_P1_AN.mp4"
    with av.open(str(video), "w") as out:
        stream = out.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.codec_context.thread_count = 1
        stream.options = {"qp": "0", "preset": "veryfast"}
        for i in range(N):
            img = source()
            ImageDraw.Draw(img).ellipse((50+i, 180, 90+i, 220), fill="gray")
            frame = av.VideoFrame.from_image(img).reformat(format="yuv420p")
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    agent.save_json(folder / "preprocessing.json", {
        "case": "B02", "cell": "B02_P1_AN", "frames": N, "fps": FPS,
        "draft_sha256": digest(video), "prompt_sha256": sha(PROMPT.encode("utf8")),
    })


def finish(draw_turn=1):
    return dict(tool='finish', reviewed_draw_turn=draw_turn, explanation='Unit-test fixture only.',
                omissions={'skipped':{},'other':['A ball_in_background was not localized reliably.']})


class Fake:
    def __init__(self, *actions):
        self.actions = iter(actions)

    def ask(self, history, turn, visual, finish_format=None):
        return dict(completion=json.dumps(next(self.actions)), finish_reason='stop')


def exercise(tmp, actions):
    return agent.run_agent(Fake(*actions), SETTINGS, 'system', 'protocol',
                           {i:source() for i in STEPS}, PROMPT, tmp)


class TestProtocol(unittest.TestCase):

    def test_masks(self):
        out = draw(source(), [example()], PROMPT, SETTINGS["marker"])
        self.assertEqual(len(out.report['accepted']), 1)
        self.assertTrue(out.svg["primer"].count('path') >= 2)
        self.assertEqual(set(out.svg), {"primer"})
        self.assertIn('#ffffe6', out.svg["primer"])
        self.assertIn('#0056c2', out.svg["primer"])
        self.assertNotIn('<text', out.svg["primer"])
        overlap = draw(source(), [example(), dict(example(), id='same')], PROMPT, SETTINGS['marker'])
        self.assertEqual(overlap.report["skipped"][0]['id'], 'same')
        for mod in (dict(prompt_evidence='fiction'),dict(rgb=[256,1,1]),dict(bbox=[0,0,999,1])):
            with self.assertRaises(ValueError):
                draw(source(), [dict(example(), **mod)], PROMPT, SETTINGS["marker"])

    def test_axes(self):
        y = np.arange(3).repeat(5)
        x = np.tile(np.arange(5),3)
        np.testing.assert_allclose(position(y,x,'long'),position(y,x,'horizontal'))
        np.testing.assert_allclose(position(y,x,'short'),position(y,x,'vertical'))

    def test_agent_review_and_crop_budget(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            drawing, note = exercise(tmp, [
                finish(),
                {'tool':'inspect_crop', 'bbox':[.65,.1,.95,.8]},
                {'tool':'inspect_crop', 'bbox':[.7,.1,.94,.8]},
                {'tool':'inspect_crop', 'bbox':[.8,.1,.95,.75]},
                {'tool':'draw_boxes', 'boxes':[example()]}, finish(5)])
            self.assertIn("rejected", primer.load(tmp/'turn_01.json'))
            self.assertIn("rejected", primer.load(tmp/'turn_04.json'))
            self.assertEqual(note['successful_crops'], 2)
            self.assertEqual(note["draw_turn"], 5)
            self.assertEqual(note["turns"], 6)
            self.assertFalse(note['no_cues'])

    def test_end_without_draw_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'budget'):
                exercise(Path(d), [finish() for _ in range(8)])

    def test_empty_review_must_disclose(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, note = exercise(tmp, [dict(tool='draw_boxes',boxes=[]),
                                     dict(finish(), omissions={'skipped':{},'other':[]}), finish()])
            self.assertTrue(note['no_cues'])
            self.assertIn("rejected", primer.load(tmp/'turn_02.json'))


    def test_exact_omissions_and_free_text(self):
        ids=['bottle_12','bottle_13','bottle_17']
        report={'accepted':[], 'skipped':[dict(id=i,reason='no clean corners') for i in ids]}
        schema=agent.finish_schema(3,report)['json_schema']['schema']
        skipped=schema['properties']['omissions']['properties']['skipped']
        self.assertEqual(skipped['required'],ids)
        self.assertFalse(skipped['additionalProperties'])
        action=finish(3)
        action['omissions']['skipped']={'bottles_12-17':'occluded'}
        with self.assertRaisesRegex(ValueError,'exact key'):
            agent.validate_finish(action,3,report)
        action['omissions']['skipped']={k:'unreliable on frame_0' for k in ids}
        agent.validate_finish(action,3,report)
        with self.assertRaisesRegex(ValueError,'duplicate JSON key'):
            agent.unpack_action('{"tool":"finish","tool":"draw_boxes"}')

    def test_required_last_draw(self):
        with tempfile.TemporaryDirectory() as d:
            tmp=Path(d)
            drawing=dict(tool='draw_boxes',boxes=[example()])
            _,note=exercise(tmp,[drawing,drawing,finish(1),finish(2)])
            self.assertEqual(note['turns'],4)
            self.assertIn('rejected',primer.load(tmp/'turn_03.json'))
            self.assertEqual(primer.load(tmp/'turn_04.json')['response_format']['type'],'json_schema')

    def test_8th_turn_finish_only(self):
        with tempfile.TemporaryDirectory() as d:
            tmp=Path(d)
            drawing=dict(tool='draw_boxes',boxes=[example()])
            _,note=exercise(tmp,[drawing]+[dict(tool='bad')]*6+[finish()])
            self.assertEqual(note['turns'],8)
            self.assertEqual(primer.load(tmp/'turn_07.json')['response_format']['type'],'json_schema')
            schema=primer.load(tmp/'turn_08.json')['response_format']['json_schema']['schema']
            self.assertEqual(schema['properties']['tool']['enum'],['finish'])
            self.assertEqual(schema['properties']['reviewed_draw_turn']['enum'],[1])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'budget'):
                exercise(Path(d),[drawing]+[dict(tool='bad')]*6+[drawing])
            self.assertFalse((Path(d)/'annotation.json').exists())

    def test_last_chance_to_draw(self):
        with tempfile.TemporaryDirectory() as d:
            tmp=Path(d)
            drawing=dict(tool='draw_boxes',boxes=[example()])
            _,note=exercise(tmp,[finish()]*6+[drawing,finish(7)])
            self.assertEqual(note['turns'],8)
            self.assertEqual(note['draw_turn'],7)
            self.assertEqual(primer.load(tmp/'turn_07.json')['response_format']['type'],'json_object')
            self.assertEqual(primer.load(tmp/'turn_08.json')['response_format']['type'],'json_schema')

    def test_verbatim_rejections(self):
        boxes=[dict(example(),prompt_evidence='nonexistent quote'),dict(example(),id='x',rgb=[0])]
        with self.assertRaisesRegex(ValueError,r'(?s)boxes\[0\].*literal.*boxes\[1\].*rgb'):
            agent.checked_boxes(boxes,PROMPT)
        with self.assertRaisesRegex(ValueError,'textures'):
            agent.checked_boxes([dict(example(),textures=[dict(example()['textures'][0],prompt_evidence='CREAM')])],PROMPT)

    def test_retry_rules(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            folder=root/'.attempts'/'B02_P1_AN_test'
            folder.mkdir(parents=True)
            def check():
                primer.check_attempts(root,'B02','P1_AN',{},True)
            with self.assertRaisesRegex(ValueError,'unfinished'):
                check()
            agent.save_json(folder/'failure.json',dict(binding={},technical_interruption=True))
            check()
            (folder/'turn_08.json').touch()
            with self.assertRaisesRegex(ValueError,'cannot resample'):
                check()
            self.assertTrue(primer.interrupted(TimeoutError()))
            self.assertFalse(primer.interrupted(ValueError('grounding failed')))


class TestDraftOffline(unittest.TestCase):
    def test_offline_roundtrip(self):
        requests = []
        class FakeOpener:
            def open(self,request,timeout):
                query=json.loads(request.data)
                requests.append(query)
                messages = query['messages']
                response = dict(tool='draw_boxes',boxes=[example()]) if len(messages)==2 else finish()
                reply = json.dumps(response)
                content = {"model":"test-fixture", "choices":[dict(finish_reason="stop", message={"content":reply})]}
                return io.BytesIO(json.dumps(content).encode())
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            base = root / "drafts"
            make_draft(base)
            run = root/'run'
            args = ['--drafts',str(base),'--cases','B02','--cells','P1_AN',
                    '--base-url','http://127.0.0.1:1/v1']
            opts = args + ['--out',str(run)]
            with patch("agent.request.build_opener",return_value=FakeOpener()):
                self.assertEqual(primer.cli(['prepare']+opts), 0)
            self.assertEqual(len(requests), 2)
            self.assertTrue(all(q["model"] == SETTINGS["model"] for q in requests))
            self.assertEqual(requests[0]["messages"][0]["content"],
                             (primer.HERE / "primer_system.txt").read_text(encoding="utf8"))
            self.assertEqual(requests[0]["messages"][1]["content"][0]["text"],
                             "Original target prompt:\n" + PROMPT)
            self.assertEqual(ARMS,('primer',))
            self.assertTrue(primer.load(run/'run.json')['schema'].endswith('.v2'))
            self.assertTrue(all(not q['chat_template_kwargs']['enable_thinking'] for q in requests))
            visual = [q for q in requests if 'response_format' in q]
            self.assertEqual([sum(z['type']=='image_url' for z in q['messages'][-1]['content']) for q in visual],[5,2])
            case = run/'B02'/'P1_AN'
            manifest = primer.load(case/'manifest.json')
            self.assertEqual(set(manifest['outputs']),{'primer'})
            self.assertEqual(manifest['review']['draw_report']['accepted'][0]['id'], 'ball')
            self.assertEqual(len({v['frames_1_to_80_decoded_yuv420p_sha256']
                                  for v in manifest['outputs'].values()}), 1)
            for arm in ARMS:
                self.assertFalse(manifest['outputs'][arm]['identical_to_baseline'])
            self.assertEqual(primer.cli(['prepare', '--resume']+opts), 0)
            self.assertEqual(primer.cli(['verify']+opts), 0)
            replay = root/'replay'
            self.assertEqual(primer.cli(['prepare']+args+['--out',str(replay),'--replay',str(run)]),0)
            for arm in ARMS:
                self.assertEqual(digest(case/(arm+'.mp4')),digest(replay/'B02'/'P1_AN'/(arm+'.mp4')))
            with self.assertRaisesRegex(ValueError, 'separate output'):
                primer.cli(['prepare','--resume','--replay',str(run)]+opts)
            turn=case/'turn_01.json'
            original=turn.read_bytes()
            value=primer.load(turn)
            value['request_sha256']='changed'
            turn.write_text(json.dumps(value))
            manifest['files_sha256'][turn.name]=digest(turn)
            (case/'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(primer.cli(['verify']+opts),1)
            turn.write_bytes(original)
            manifest['files_sha256'][turn.name]=digest(turn)
            (case/'manifest.json').write_text(json.dumps(manifest))
            (case/'primer.mp4').write_bytes(b'invalid')
            self.assertEqual(primer.cli(['verify']+opts), 1)  # intentionally corrupted test output
            self.assertEqual(primer.cli(['prepare','--resume']+opts), 1)


if __name__ == '__main__':
    unittest.main()
