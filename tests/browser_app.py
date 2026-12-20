"""선택 실행. Playwright와 Chromium을 준비한 뒤 python -m unittest discover -s tests -p browser_app.py"""

from contextlib import chdir
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from app import LocalServer
from experiment import controls
import model_profiles
from web.session import Session


class LocalWindow(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory(prefix="Baby 화면 "))))
        # 이 컴퓨터의 GPU·Ollama와 무관하게 같은 장비와 설치 목록으로 확인한다.
        self.enterContext(patch.dict(os.environ, AGI_OLLAMA_CHAT_URL=model_profiles.CHAT_URL, AGI_OLLAMA_MODEL=""))
        self.enterContext(patch("model_profiles.detect", return_value=model_profiles.Profile(
            "RTX 5070 · VRAM 12GB", 7, 14, "nvidia")))
        self.tags = [model_profiles.MODELS[7], model_profiles.MODELS[14]]
        self.enterContext(patch("web.gguf.request", side_effect=self.ollama))
        self.session = Session()
        server = self.enterContext(LocalServer(self.session))
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        playwright = self.enterContext(sync_playwright())
        browser = playwright.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        self.addCleanup(browser.close)
        context = browser.new_context(viewport={"width": 390, "height": 780}, accept_downloads=True)
        self.addCleanup(context.close)
        self.page = context.new_page()
        self.page.set_default_timeout(5000)
        self.page.goto(f"http://{server.host}/#{server.key}")

    def ollama(self, server, method, path, body=None, **kwargs):
        if path == "/api/tags":
            return {"models": [{"name": name, "digest": name, "details": {"format": "gguf"}} for name in self.tags]}
        if path == "/api/delete" and method == "DELETE":
            self.tags.remove(body["model"])
            return True
        return {"capabilities": ["completion"]}


class StorageScreenTests(LocalWindow):
    def test_model_files_need_confirmation_and_ocr_keeps_observation_off(self):
        page = self.page
        page.click("#inspect")
        page.click("#filePanel summary")
        with patch("web.session.subprocess.Popen") as child:
            child.return_value.__enter__.return_value.returncode = 0
            page.click("#prepareEmbedding")
            page.click("#back")
            child.assert_not_called()
            page.click("#prepareVision")
            page.click("#confirm")
            expect(page.locator("#modelInstallNote")).to_contain_text("시각 모델 준비 완료")
            self.assertEqual(child.call_args.args[0][-1], "vision")
        page.click("#switchVision")
        expect(page.locator("#visionMode")).to_contain_text("OCR)만")
        expect(page.locator("#observe")).not_to_be_checked()
        self.assertEqual(self.session.requested_model()["vision"], "ocr")
        page.click("#switchVision")
        expect(page.locator("#switchVision")).to_have_text("OCR만 사용")
        self.assertNotIn("vision", self.session.requested_model())

    def test_delete_uses_the_confirmed_tag_only_and_refreshes_other_tabs(self):
        page = self.page
        other = page.context.new_page()
        other.goto(page.url)
        tag = self.tags[0]
        Path("runtime_state.json").write_text(json.dumps({
            "model_info": tag, "model_choices": {"on": tag, "off": tag}
        }), encoding="utf-8")
        self.session.reload_saved_state()
        for tab in (page, other):
            tab.click("#inspect")
            tab.click("#modelPanel summary")
            tab.select_option("#modelSlot", "on")
            expect(tab.locator("#modelMeta")).to_contain_text("설치됨")
        page.click("#deleteModel")
        expect(page.locator("#detail")).to_contain_text(tag)
        page.click("#back")
        self.assertIn(tag, self.tags)
        page.click("#deleteModel")
        page.click("#confirm")
        for tab in (page, other):
            expect(tab.locator("#modelMeta")).to_contain_text("미설치")
            expect(tab.locator("#modelInfo")).to_contain_text("지난 실행의 추론 모델")
        self.assertEqual(Session().model_choices, {"on": "", "off": ""})
        self.assertEqual(self.tags, [model_profiles.MODELS[14]])

    def test_recent_selection_follows_the_preview_and_does_not_delete_turns(self):
        page = self.page
        source = Path("recent_context.json")
        expect(page.locator("#recentExperiment")).to_be_hidden()
        turns = [
            dict(dad="가람은 12월부터 원", thought="<b>단위</b>"),
            dict(dad="요일", baby="확인할게요.\n월요일", notice="중단 요청", time="2026-12-20 23:59:00",
                 reply_time="2026-12-20 23:59:33", reply_end="2026-12-21 00:00:08"),
        ]
        source.write_text(json.dumps(turns), encoding="utf-8")
        self.session.reload_saved_state()
        page.click("#recentExperiment summary")
        expect(page.locator("#recentTurns")).to_contain_text("<b>단위</b>")
        expect(page.locator("#recentTurns")).to_contain_text("Baby · 확인할게요. 월요일 중단 요청")
        page.check("#omitAll")
        expect(page.locator("#recentExperiment summary")).to_contain_text("2/2")
        page.locator("#recentTurns input").last.uncheck()
        page.check("#observe")
        expect(page.locator("#screenHint")).to_be_visible()
        self.session.reload_saved_state()
        page.wait_for_function("version => current.version === version", arg=self.session.state_version)
        expect(page.locator("#recentTurns input").first).to_be_checked()
        page.uncheck("#observe")
        source.write_text(json.dumps(turns[::-1]), encoding="utf-8")
        page.click("#start")
        expect(page.locator("#warning")).to_contain_text("최근 대화가 바뀌었어요")
        self.assertFalse(self.session.start_requested.is_set())
        expect(page.locator("#recentTurns input:checked")).to_have_count(0)
        page.locator("#recentTurns input").last.press("Space")
        page.click("#start")
        self.assertTrue(self.session.start_requested.wait(5))
        self.assertEqual(self.session.recent_selection.omitted, (2,))
        self.assertEqual(json.loads(source.read_bytes()), turns[::-1])
        self.session.report("history", self.session.recent_selection.turns)
        self.session.report("state", dict(body_state={}, eyes_enabled=False))
        expect(page.locator(".user time").first).to_have_text("23:59")
        stamp = page.locator(".baby time")
        expect(stamp).to_have_text("23:59:33 ~ 00:00:08")
        expect(stamp).to_have_attribute("title", "2026-12-20 23:59:33 ~ 2026-12-21 00:00:08")

    def test_batch_groups_shards_skips_conflicts_and_preserves_selection_on_partial_failure(self):
        page = self.page
        page.click("#inspect")
        page.click("#modelPanel summary")
        page.select_option("#modelChoice", "+")
        page.click("#applyModel")
        created = []

        def respond(server, method, path, body=None, **kwargs):
            if path == "/api/create":
                created.append(body)
                if body["model"] == "baby-large:latest":
                    raise ValueError("지원하지 않는 모델")
                self.tags.append(body["model"])
                return {"status": "success"}
            return True if path.startswith("/api/blobs/") else self.ollama(server, method, path, body)

        names = ["large.gguf", "other-00002-of-00002.gguf", "small (1).gguf",
                 "other-00001-of-00002.gguf", "missing-00002-of-00002.gguf", "model.safetensors"]
        with patch("web.gguf.request", side_effect=respond):
            page.set_input_files("#modelFiles", [
                dict(name=name, mimeType="application/octet-stream", buffer=b"GGUF" + bytes([i]) * 48)
                for i, name in enumerate(names)
            ])
            expect(page.locator("#importList")).to_contain_text("분할 파일")
            expect(page.locator("#modelError")).to_contain_text("Safetensors")
            page.fill("#modelAlias2", "other")
            expect(page.locator("#useModel")).to_have_text("2개 등록")
            page.fill("#modelAlias2", "small")
            expect(page.locator("#useModel")).to_have_text("3개 등록")
            page.click("#useModel")
            expect(page.locator("#importList")).to_contain_text("지원하지 않는 모델")
            expect(page.locator("#importList").get_by_text("등록 완료", exact=True)).to_have_count(2)
            self.assertEqual([item["model"] for item in created],
                             ["baby-large:latest", "baby-other:latest", "baby-small:latest"])
            self.assertEqual(set(created[1]["files"]), {names[1], names[3]})
            self.assertIsNone(self.session.requested_model())
            page.fill("#modelAlias", "retry")
            page.click("#useModel")
            expect(page.locator("#importList").get_by_text("등록 완료", exact=True)).to_have_count(3)
            self.assertEqual(len(created), 4)
            self.assertIsNone(self.session.requested_model())
            page.click("#closeModel")
            expect(page.locator('#modelChoice option[value="baby-other:latest"]')).to_have_count(1)

    def test_safetensors_folder_sends_only_model_files(self):
        page = self.page
        page.click("#inspect")
        page.click("#modelPanel summary")
        page.select_option("#modelChoice", "+")
        page.click("#applyModel")
        root = Path("tiny-model")
        root.mkdir()
        (root / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
        (root / "config.json").write_text("{}", encoding="utf-8")
        (root / "private.txt").write_text("private", encoding="utf-8")
        (root / "nested").mkdir()
        (root / "nested/tokenizer.json").write_text("{}", encoding="utf-8")
        page.set_input_files("#modelFolder", str(root.resolve()))
        expect(page.locator("#importList")).to_contain_text("토크나이저")
        expect(page.locator("#useModel")).to_be_disabled()
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        created = []

        def respond(server, method, path, body=None, **kwargs):
            if path == "/api/create":
                created.append(body)
                self.tags.append(body["model"])
                return {"status": "success"}
            if path == "/api/tags":
                data = self.ollama(server, method, path)
                for row in data["models"]:
                    if row["name"] == "baby-tiny-model:latest":
                        row["details"]["format"] = "safetensors"
                return data
            return True if path.startswith("/api/blobs/") else self.ollama(server, method, path, body)

        with patch("web.gguf.request", side_effect=respond):
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"v": "missing.safetensors"}}), encoding="utf-8")
            page.set_input_files("#modelFolder", str(root.resolve()))
            page.click("#useModel")
            expect(page.locator("#importList")).to_contain_text("색인과 실제 조각")
            self.assertFalse(created)
            index.write_text(json.dumps({"weight_map": {"v": "model.safetensors"}}), encoding="utf-8")
            with page.expect_file_chooser() as picker:
                page.click("#pickFolder")
            picker.value.set_files(str(root.resolve()))
            page.click("#useModel")
            expect(page.locator("#modelDialog")).not_to_be_visible()
            self.assertEqual(set(created[0]["files"]), {"model.safetensors", index.name, "config.json", "tokenizer.json"})
            self.assertEqual(self.session.requested_model()["off"], "baby-tiny-model:latest")

    def test_gguf_registration_applies_to_the_shown_screen_state_and_the_default_can_return(self):
        page = self.page
        page.click("#inspect")
        requests = []
        resume = threading.Event()

        def respond(server, method, path, body=None, **kwargs):
            if path == "/api/create":
                if not resume.wait(10):
                    raise TimeoutError("등록 창을 닫기 전에 대기 시간이 지났습니다.")
                requests.append(body)
                self.tags.append(body["model"])
                return {"status": "success"}
            return True if path.startswith("/api/blobs/") else self.ollama(server, method, path, body)

        parts = [dict(name=f"qwen-0000{i}-of-00002.gguf", mimeType="application/octet-stream",
                      buffer=b"GGUF" + bytes([i]) * 48) for i in (2, 1)]
        page.click("#modelPanel summary")
        choice = page.locator("#modelChoice")
        with patch("web.gguf.request", side_effect=respond):
            # 시작 전에는 ‘시작할 때 화면 관찰 켜기’를 따른다. 꺼 둔 상태이므로 끌 때 쓸 모델을 고른다.
            expect(page.locator("#modelSlot")).to_have_value("off")
            page.select_option("#modelChoice", "+")
            expect(page.locator("#applyModel")).to_have_text("모델 등록…")
            page.click("#applyModel")
            page.set_input_files("#modelFiles", parts[:1])
            expect(page.locator("#modelPolicy")).to_contain_text("끌 때")
            expect(page.locator("#useModel")).to_be_disabled()
            expect(page.locator("#importList")).to_contain_text("분할 파일")
            expect(page.locator("#modelDialog")).to_be_visible()
            self.assertFalse(requests)
            page.set_input_files("#modelFiles", parts)
            expect(page.locator("#modelAlias")).to_have_value("qwen")
            try:
                page.click("#useModel")
                expect(page.locator("#modelProgress")).to_contain_text("모델 등록 중")
                page.click("#closeModel")
                expect(page.locator("#applyModel")).to_be_disabled()
                page.click("#quit")
                expect(page.locator("#detail")).to_contain_text("모델 등록이 중단")
                page.click("#back")
            finally:
                resume.set()
            expect(page.locator("#modelInstallNote")).to_contain_text("시작할 때 적용 · 켤 때 기본 모델 · 끌 때 baby-qwen:latest")
            self.assertEqual(set(requests[0]["files"]), {part["name"] for part in parts})
            self.assertEqual(self.session.requested_model(), {"on": "", "off": "baby-qwen:latest"})
            page.reload()
            if not page.locator("#modelPanel").is_visible():
                page.click("#inspect")
            page.click("#modelPanel summary")
            expect(choice).to_have_value("baby-qwen:latest")
            page.select_option("#modelChoice", "+")
            page.click("#applyModel")
            page.set_input_files("#modelFiles", parts)
            expect(page.locator("#useModel")).to_be_disabled()
            expect(page.locator("#importList")).to_contain_text("이미 있어요")
            self.assertEqual(page.locator("#modelFiles").evaluate("e => e.files.length"), 2)
            self.assertEqual(len(requests), 1)
            # 등록하지 않고 닫으면 요청해 둔 모델을 다시 보여 준다.
            page.click("#closeModel")
            expect(choice).to_have_value("baby-qwen:latest")
            page.select_option("#modelChoice", "")
            page.click("#applyModel")
            expect(page.locator("#modelInstallNote")).to_contain_text("끌 때 기본 모델")
            self.assertEqual(self.session.requested_model(), {"on": "", "off": ""})

    def test_cleanup_invalidates_the_other_tabs_preview_even_on_partial_failure(self):
        preview = {"rows": [{"label": "hot", "id": "a", "document": "기록 漢"}], "revision": "first"}
        self.enterContext(patch("app.cleanup_preview", return_value=preview))
        self.enterContext(patch("app.remove_reviewed", side_effect=RuntimeError("일부만 삭제됐어요.")))
        page = self.page
        other = page.context.new_page()
        other.goto(page.url)
        for tab in (page, other):
            tab.click("#inspect")
            tab.click('[data-view="memory"]')
            tab.click("#cleanup summary")
            tab.click("#preview")
            expect(tab.locator("#targets")).to_contain_text("기록 漢")
        page.click("#remove")
        page.fill("#confirmation", "삭제")
        page.click("#confirm")
        expect(page.locator("#cleanupResult")).to_contain_text("일부만 삭제")
        expect(other.locator("#targets")).to_be_empty()
        expect(other.locator("#remove")).to_be_hidden()
        expect(page.locator("#cleanupResult")).to_contain_text("다시 확인")

    def test_other_tab_invalidates_hidden_records_and_stale_start(self):
        page = self.page
        Path("facts.json").write_text('{"호칭":"엄마"}', encoding="utf-8")
        page.click("#inspect")
        page.click('[data-view="memory"]')
        page.select_option("#category", "facts")
        expect(page.locator("#rows")).to_contain_text("엄마")
        page.click('[data-view="status"]')
        other = page.context.new_page()
        other.goto(page.url)
        other.click("#inspect")
        other.click('[data-view="memory"]')
        other.get_by_text("실험 상태 백업·복원", exact=True).click()
        other.select_option("#scope", "facts")
        other.click("#reset")
        other.click("#confirm")
        expect(other.locator("#storageResult")).to_contain_text("초기화했어요")
        error = page.evaluate("""() => api("action", {action:"start", id:"stale", version:0, observe:true})
            .catch(e => e.message)""")
        self.assertIn("달라졌어요", error)
        self.assertEqual(self.session.phase, "ready")
        expect(page.locator("#rows article")).to_have_count(0)
        page.click('[data-view="memory"]')
        expect(page.locator("#count")).to_contain_text("저장된 기록이 없어요")
        expect(page.locator("#rows")).to_be_empty()

    def test_backup_cancel_reset_restore_and_graph(self):
        page = self.page
        Path("facts.json").write_text('{"호칭":"엄마"}', encoding="utf-8")
        page.click("#inspect")
        page.click('[data-view="memory"]')
        page.get_by_text("실험 상태 백업·복원", exact=True).click()
        page.select_option("#scope", "facts")
        with page.expect_download() as download:
            page.click("#backup")
        path = Path("baseline.zip")
        download.value.save_as(path)
        page.click("#reset")
        page.click("#back")
        self.assertTrue(Path("facts.json").exists())
        page.click("#reset")
        page.click("#confirm")
        expect(page.locator("#storageResult")).to_contain_text("초기화했어요")
        self.assertFalse(Path("facts.json").exists())
        page.set_input_files("#zip", str(path))
        page.click("#restore")
        page.click("#confirm")
        expect(page.locator("#storageResult")).to_contain_text("복원했어요")
        self.assertEqual(json.loads(Path("facts.json").read_text(encoding="utf-8")), {"호칭": "엄마"})
        page.click("#inspect")
        page.click("#start")
        self.assertTrue(self.session.start_requested.wait(5), "앱이 시작 요청을 받지 못했습니다.")
        for valence in (0.25, -0.5):
            self.session.report("state", dict(body_state={"asleep": False, "sleep_source": ""}, eyes_enabled=False,
                                              mood=0.2, valence=valence))
        page.click("#inspect")
        page.click('[data-view="status"]')
        page.click("#trend")
        slider = page.get_by_role("slider", name="상태 기록 선택")
        expect(page.locator("canvas")).to_have_accessible_name("세로축은 −1에서 +1까지의 정서 값, 가로축은 기록 순서입니다. 실선은 유쾌도, 점선은 기분입니다.")
        expect(page.locator("#readerBody")).to_contain_text("기록 2 / 2")
        expect(page.locator("#readerBody")).to_contain_text("유쾌도 -0.5")
        slider.press("Home")
        expect(page.locator("#readerBody")).to_contain_text("기록 1 / 2")
        expect(page.locator("#readerBody")).to_contain_text("유쾌도 0.25")
        page.press("#reader", "Escape")
        page.click('[data-view="memory"]')
        expect(page.locator("#reset")).to_be_disabled()

    def test_notes_keep_discarded_pages_visible_to_the_researcher(self):
        from notes import change_note, load_notes

        change_note("write_note", {"text": "111의 제곱", "group": "놀이"})
        change_note("discard_note", {"id": next(iter(load_notes()))})
        page = self.page
        page.click("#inspect")
        page.click('[data-view="memory"]')
        page.select_option("#category", "notes")
        expect(page.locator("#rows")).to_contain_text("휴지통 · 놀이")
        expect(page.locator("#rows")).to_contain_text("111의 제곱")

    def test_repeating_a_comparison_keeps_the_first_run_log(self):
        page = self.page
        Path("facts.json").write_text('{"단위":"원"}', encoding="utf-8")
        pending = {"model_read": False, "tool_result": {"name": "read_diary_file", "status": "success"}}
        Path("runtime_state.json").write_text(json.dumps({"last_experience": pending}), encoding="utf-8")
        page.click("#inspect")
        page.click('[data-view="memory"]')
        page.get_by_text("실험 상태 백업·복원", exact=True).click()
        with page.expect_download() as download:
            page.click("#backup")
        download.value.save_as("기준.zip")
        Path("activity_logs").mkdir()
        record = Path("activity_logs/첫 실행.txt")
        record.write_text("17원", encoding="utf-8")
        Path("facts.json").write_text('{"단위":"천 원"}', encoding="utf-8")
        page.set_input_files("#zip", "기준.zip")
        page.select_option("#scope", "all")
        page.click("#restore")
        expect(page.locator("#detail")).to_contain_text("활동 기록까지")
        page.press("#dialog", "Escape")
        page.select_option("#scope", "experiment")
        page.click("#restore")
        expect(page.locator("#detail")).to_contain_text("기준.zip")
        page.click("#confirm")
        expect(page.locator("#storageResult")).to_contain_text("활동 기록 유지")
        self.assertEqual(json.loads(Path("facts.json").read_bytes()), {"단위": "원"})
        self.assertEqual(record.read_text(encoding="utf-8"), "17원")
        page.select_option("#scope", "memory")
        page.click("#reset")
        expect(page.locator("#detail")).to_contain_text("일기 본문")
        page.click("#back")


class BrowserAppTests(LocalWindow):
    def setUp(self):
        super().setUp()
        self.page.click("#start")
        self.assertTrue(self.session.start_requested.wait(5), "앱이 시작 요청을 받지 못했습니다.")
        self.session.report("state", dict(body_state={}, eyes_enabled=False))
        self.page.wait_for_selector("#message")

    def test_confirm_missing_model_and_retry_after_failed_download(self):
        page = self.page
        page.click("#inspect")
        page.click('[data-view="status"]')
        installed = []
        expected = ["qwen2.5:14b-instruct-q4_K_M"]
        failures = ["디스크 공간 부족"]

        def pull(server, name, report, stopped):
            if failures:
                raise OSError(failures.pop())
            installed.append(name)

        with patch("model_profiles.missing_models", side_effect=lambda slots: ("http://localhost", [
            name for name in expected if name not in installed
        ])), patch("model_profiles.pull_model", side_effect=pull) as download:
            page.click("#modelPanel summary")
            page.click("#prepareModel")
            expect(page.locator("#detail")).to_contain_text(expected[0])
            page.press("#dialog", "Escape")
            download.assert_not_called()
            for status in ("디스크 공간 부족", "설치 완료"):
                page.click("#prepareModel")
                page.click("#confirm")
                expect(page.locator("#modelInstallNote")).to_contain_text(status)
            expect(page.locator("#modelInstallNote")).to_contain_text("다음 작업 전에 적용")
            expect(page.locator("#prepareModel")).to_be_disabled()
            self.assertEqual(self.session.requested_model(), {"on": "", "off": ""})
            self.session.report("model_done", {"on": "", "off": ""})
            page.click("#prepareModel")
            expect(page.locator("#detail")).to_contain_text("모두 설치")
            self.assertEqual(download.call_count, 2)
            self.assertEqual(installed, expected)

    def test_models_are_chosen_per_screen_state_with_install_status_and_confirmed_download(self):
        page = self.page
        exaone = "exaone3.5:7.8b-instruct-q4_K_M"
        moe = "gemma4:26b-a4b-it-q4_K_M"
        small = model_profiles.MODELS[7]
        body = dict(asleep=False, sleep_source="")
        self.session.report("state", dict(body_state=body, eyes_enabled=True, model_info="Qwen2.5 7B",
                                          model_label="Qwen2.5 7B"))
        page.click("#inspect")
        page.click('[data-view="status"]')
        page.click("#modelPanel summary")
        choice, apply = page.locator("#modelChoice"), page.locator("#applyModel")
        expect(page.locator("#modelSlot")).to_have_value("on")
        expect(choice.locator("option").first).to_have_text("Qwen2.5 7B · 기본")
        expect(choice.locator(f'option[value="{moe}"]')).to_be_enabled()
        page.select_option("#modelChoice", model_profiles.MODELS[32])
        expect(page.locator("#modelHint")).to_contain_text("RAM")
        expect(page.locator("#modelHint")).not_to_contain_text("도구 호출")
        page.select_option("#modelChoice", "")
        expect(apply).to_be_disabled()
        downloads = []

        def pull(server, name, report, stopped):
            downloads.append(name)
            self.tags.append(name)

        with patch("model_profiles.pull_model", side_effect=pull):
            # 키보드로 골라도 고르는 것만으로는 받지 않고, 받기 전에 대상과 용량을 확인한다.
            choice.focus()
            for _ in range(3):
                page.keyboard.press("ArrowDown")
            expect(choice).to_have_value(exaone)
            expect(page.locator("#modelHint")).to_contain_text("도구 호출")
            expect(apply).to_have_text("다운로드 후 적용")
            expect(page.locator("#modelMeta")).to_contain_text("4.8GB")
            page.click("#applyModel")
            expect(page.locator("#detail")).to_contain_text("EXAONE 3.5 7.8B · 4.8GB")
            expect(page.locator("#detail")).to_contain_text("켤 때")
            page.press("#dialog", "Escape")
            # 상태 갱신이 이어져도 아직 적용하지 않은 선택은 남는다.
            page.wait_for_timeout(1300)
            expect(choice).to_have_value(exaone)
            self.assertFalse(downloads)
            page.click("#applyModel")
            page.click("#confirm")
            note = page.locator("#modelInstallNote")
            expect(note).to_contain_text("설치 완료 · EXAONE 3.5 7.8B")
            expect(note).to_contain_text("다음 작업 전에 적용 · 켤 때 EXAONE 3.5 7.8B · 끌 때 기본 모델")
        self.assertEqual(downloads, [exaone])
        self.assertEqual(self.session.requested_model(), {"on": exaone, "off": ""})
        expect(apply).to_be_disabled()
        self.session.report("state", dict(body_state=body, eyes_enabled=True, model_info=exaone))
        self.session.report("model_done", {"on": exaone, "off": ""})
        expect(choice.locator("option:checked")).to_have_text("EXAONE 3.5 7.8B")
        expect(page.locator("#modelMeta")).to_contain_text("설치됨")
        expect(apply).to_have_text("적용")
        expect(apply).to_be_disabled()

        # 전환 확인이 실패해 기본 모델로 돌아간 경우에만 같은 선택을 다시 적용할 수 있다.
        self.session.report("state", dict(body_state=body, eyes_enabled=True, model_info=small, automatic_model=True))
        expect(apply).to_have_text("다시 적용")
        expect(apply).to_be_enabled()
        page.select_option("#modelSlot", "off")
        expect(choice).to_have_value("")
        expect(choice.locator("option").first).to_have_text("Qwen2.5 14B · 기본")
        expect(choice.locator(f'option[value="{moe}"]')).to_be_enabled()
        expect(choice.locator(f'option[value="{exaone}"]')).to_have_text("EXAONE 3.5 7.8B")
        page.select_option("#modelChoice", moe)
        expect(apply).to_have_text("다운로드 후 적용")
        expect(page.locator("#modelMeta")).to_contain_text("18.0GB")
        expect(page.locator("#modelHint")).to_contain_text("RAM")
        # 좁은 창에서도 긴 항목이 화면 밖으로 넘치지 않는다.
        box = choice.bounding_box()
        self.assertLessEqual(box["x"] + box["width"], 390)
        # 목록을 읽은 뒤 지워진 비교 모델은 다시 확인하면 다운로드 대상으로 돌아간다.
        page.select_option("#modelChoice", small)
        self.tags.remove(small)
        page.click("#applyModel")
        expect(page.locator("#modelHint")).to_contain_text("목록을 다시 확인")
        self.assertIsNone(self.session.requested_model())
        page.click("#reloadModels")
        expect(choice.locator(f'option[value="{small}"]')).to_contain_text("미설치")
        expect(apply).to_have_text("다운로드 후 적용")
        expect(page.locator("#modelMeta")).to_contain_text("4.7GB")
        expect(page.locator("#modelHint")).to_be_hidden()

    def test_mac_list_explains_the_large_model_and_shows_a_carried_choice_as_the_default(self):
        page = self.page
        small, large = model_profiles.MODELS[7], model_profiles.MODELS[32]
        self.session.report("state", dict(body_state=dict(asleep=False, sleep_source=""), eyes_enabled=True,
                                          model_info="Qwen2.5 7B", model_label="Qwen2.5 7B"))
        page.click("#inspect")
        page.click('[data-view="status"]')
        page.click("#modelPanel summary")
        choice, hint = page.locator("#modelChoice"), page.locator("#modelHint")
        listed = choice.locator('optgroup[label="기본 및 비교 모델"] option')
        expect(listed).to_have_count(len(model_profiles.CHOICES))
        # 다른 장비에서 가져온 선택이 이 장비의 기본 모델과 같으면 없는 모델로 보이지 않는다.
        self.session.profile = model_profiles.Profile("Apple M4 Pro · 통합 메모리 24GB", 7, 14, "apple")
        self.session.choose_model("on", small)
        expect(page.locator("#modelInstallNote")).to_contain_text("켤 때 Qwen2.5 7B")
        self.session.report("model_done", {"on": small, "off": ""})
        expect(listed.first).to_have_text("Qwen2.5 7B · 기본")
        expect(choice).to_have_value("")
        expect(page.locator("#applyModel")).to_have_text("기본값 적용")
        expect(choice.locator('option:has-text("설치 목록에 없음")')).to_have_count(0)
        expect(hint).to_be_hidden()
        page.select_option("#modelChoice", large)
        expect(hint).to_contain_text("통합 메모리")
        expect(page.locator("#applyModel")).to_have_text("다운로드 후 적용")
        expect(page.locator("#modelMeta")).to_contain_text("19.9GB")
        page.select_option("#modelSlot", "off")
        expect(listed.first).to_have_text("Qwen2.5 14B · 기본")
        expect(hint).to_be_hidden()

    def test_download_matches_the_saved_file_and_recovers_after_failure(self):
        page = self.page
        page.click("#inspect")
        page.click('[data-view="memory"]')
        page.get_by_text("기억 다운로드", exact=True).click()
        path = Path("debug_dumps/full_agi_text_dump_123.txt")
        path.parent.mkdir()
        path.write_bytes("기억과 일기\r\n".encode())
        with patch("app.export_records", side_effect=[ValueError("조회 실패"), path]):
            page.click("#export")
            expect(page.locator("#downloadStatus")).to_contain_text("조회 실패")
            with page.expect_download() as pending:
                page.click("#export")
            received = pending.value
            self.assertEqual(received.suggested_filename, path.name)
            self.assertEqual(received.path().read_bytes(), path.read_bytes())
            expect(page.get_by_role("link", name="다시 다운로드")).to_be_visible()

    def test_previous_prediction_and_tool_result_use_their_own_comparisons(self):
        page = self.page
        zero = dict(JOY=0, SAD=0, ANG=0)
        source = dict(id="seed_1", share=1, valence=0, excerpt="<b>처음 기억</b>")
        report = dict(embedding_view="이번 말과 <이전 대화>", estimate=zero, valence=0, arousal=0.5, threshold=0.3, sources=[source],
                      after=dict(label="NEUTRAL (CALM)", valence=0, arousal=0.1, mood=0))
        self.session.report("user", "계산해 줘")
        self.session.report("inference", dict(
            index=1, status="ok", memories=[], prediction_target="tool", prediction=zero,
            assessment=dict(report, expected=None, error=None, stored=None, excluded_retrieved=True),
        ))
        self.session.report("tool_assessment", dict(
            report, expected=zero, error=0, stored=None, gaps=zero, raw_error=0, smoothing_cutoff=0.15,
        ))
        self.session.report("baby", "결과")
        page.click("#thread button")
        page.locator(".inference > summary").click()
        expect(page.locator(".inference")).to_contain_text("비교할 예측이 없어")
        expect(page.get_by_text("비교 실험 중", exact=False)).to_have_count(1)
        expect(page.get_by_text("듣기 전 예측", exact=True)).to_be_visible()
        expect(page.get_by_text("들은 뒤 반응", exact=True)).to_be_visible()
        expect(page.get_by_text("도구 결과를 볼 때의 정서 예측", exact=True)).to_be_visible()
        page.get_by_text("도구 결과를 받은 뒤의 정서", exact=True).click()
        expect(page.get_by_role("rowheader", name="결과를 보기 전 예측")).to_be_visible()
        expect(page.get_by_role("rowheader", name="결과를 본 뒤 반응")).to_be_visible()
        expect(page.get_by_text("예측 오차(RPE) 0", exact=True)).to_be_visible()
        page.get_by_text("정서 기억 1건과 계산 과정", exact=True).last.click()
        expect(page.get_by_text("<b>처음 기억</b>", exact=True).last).to_be_visible()
        page.get_by_role("button", name="검색에 쓴 내용 보기").click()
        expect(page.locator("#readerBody")).to_have_text("이번 말과 <이전 대화>")

    def test_retrieval_sources_and_draft_weights_are_distinct(self):
        page = self.page
        self.session.report("controls", controls(None, None, None, None, None)[1])
        self.session.report("state", dict(body_state=dict(asleep=False, sleep_source=""), eyes_enabled=False))
        self.session.report("user", "어떤 단위였지?")
        self.session.report("inference", dict(
            index=1, status="ok", assessment=dict(sources=[{}]),
            contact_preference_in_prompt=False, contact_preference=0,
            burden=0.5,
            prompt_tokens=1234, cached_tokens=920, prompt_ns=23500000, generation_ns=140000000,
            memories=[dict(storage="cold", text="cold", embedding_mode="split", embedding_chunks=3),
                      dict(storage="hot", text="hot"), dict(storage="diary", text="diary")],
            recent_count=1, context_sources=["recent", "facts"], initial_context=dict(recent="앞 대화", facts="단위"),
        ))
        self.session.report("baby", "확인했어.")
        page.click("#thread button")
        for label in ("사건 기억(단기) 1건", "장기 보관 기억 1건", "정서 기억 1건", "일기 본문 1건", "최근 대화 1건", "사실 수첩"):
            expect(page.locator(".memoryTags")).to_contain_text(label)
        page.click(".inference summary")
        expect(page.locator(".inference")).to_contain_text("0.50")
        expect(page.locator(".inference")).to_contain_text("0 중립 · 추론에서 가림")
        expect(page.locator(".inference")).to_contain_text("입력 재사용 920")
        expect(page.locator(".inference")).to_contain_text("입력 처리 23.5ms · 생성 140ms")
        page.get_by_role("button", name="사건 기억·일기·메모 3건 보기").click()
        expect(page.locator("#readerBody article").first).to_contain_text("장기 보관 기억")
        expect(page.locator("#readerBody article").first).to_contain_text("전체 분할 · 입력 3개")
        expect(page.locator("#readerBody article").nth(1)).to_contain_text("기록 없음")
        expect(page.locator("#readerBody article").last).not_to_contain_text("검색 벡터")
        page.press("#reader", "Escape")
        page.click('[data-view="experiment"]')
        page.locator("#fields").get_by_text("정서 판단", exact=True).click()
        expect(page.locator("#blendExample")).to_contain_text("사건 없이 50%")
        page.fill("#set-CURRENT_VIEW_WEIGHT", "0.2")
        expect(page.locator("#blendExample")).to_contain_text("사건과 함께 80%")
        page.get_by_text("정서 학습", exact=True).click()
        expect(page.locator("#gainFormula")).to_have_text("반응(−1) × 65% + 예측(+1) × 35%")
        expect(page.locator("#gainExample")).to_contain_text("-0.3")
        page.fill("#set-SURPRISE_ENCODING_GAIN", "1")
        expect(page.locator("#gainExample")).to_contain_text("유쾌도 1")
        page.fill("#set-LEARNING_THRESHOLD", "0.7")
        expect(page.locator("#gainFormula")).to_be_empty()
        expect(page.locator("#gainExample")).to_contain_text("갱신하지 않아요")
        page.click("#revert")
        expect(page.locator("#gainExample")).to_contain_text("-0.3")
        self.assertIsNone(self.session.requested_settings())

    def test_graph_keeps_record_numbers_and_links_only_the_active_turn(self):
        page = self.page
        state = dict(body_state=dict(asleep=False, sleep_source=""), eyes_enabled=False, mood=0.2, valence=0.4)
        for _ in range(400):
            self.session.report("state", state)
        self.session.action(dict(action="send", id="question", text="어떤 단위야?"))
        self.session.report("user", self.session.get_and_clear())
        self.session.report("inference", dict(index=1, status="ok", memories=[]))
        self.session.report("state", state)
        self.session.report("activity", "rest")
        self.session.report("state", state)
        page.click("#inspect")
        page.click("#trend")
        slider = page.get_by_role("slider", name="상태 기록 선택")
        link = page.locator("#readerBody").get_by_role("button", name="활동 보기")
        expect(page.locator("#readerBody")).to_contain_text("기록 402 / 402")
        expect(link).to_be_hidden()
        slider.press("Home")
        expect(page.locator("#readerBody")).to_contain_text("기록 3 / 402")
        slider.press("End")
        slider.press("ArrowLeft")
        expect(page.locator("#readerBody")).to_contain_text("기록 401 / 402 · 작업 1")
        link.click()
        expect(page.locator("#trace .turn")).to_contain_text("작업 1 · 어떤 단위야?")
        expect(page.locator(".inference > summary")).to_be_focused()

    def test_rounding_does_not_hide_the_two_emotion_cutoffs(self):
        zero = dict(JOY=0, SAD=0, ANG=0)
        delta = dict(zero, JOY=0.449997)
        self.session.report("user", "확인")
        self.session.report("inference", dict(index=1, status="ok", memories=[], assessment=dict(
            expected=delta, estimate=zero, gaps=delta, valence=0, arousal=0.5, sources=[],
            raw_error=0.149999, smoothing_cutoff=0.15, error=0.0749995, threshold=0.075, stored=None,
            after=dict(label="NEUTRAL", valence=0, arousal=0.5, mood=0),
        )))
        self.session.report("baby", "확인했어요.")
        self.page.click("#thread button")
        self.page.click(".inference > summary")
        verdict = self.page.locator(".inference .verdict")
        expect(verdict).to_contain_text("÷ 3 ≈ 0.149999")
        expect(verdict).to_contain_text("예측 오차(RPE) 0.0749995")

    def test_current_error_uses_the_earlier_forecast(self):
        # 화면에 두 예측이 같이 있어도 이번 오차와 다음 대화의 값을 구분할 수 있어야 한다.
        self.session.report("user", "다시 생각해 볼래?")
        self.session.report("inference", dict(
            index=1, status="ok", model="qwen2.5:14b", memories=[], prediction_target="user",
            prediction=dict(JOY=0, SAD=0.61, ANG=0),
            assessment=dict(
                expected=dict(JOY=0.37, SAD=0.63, ANG=0), estimate=dict(JOY=0.1647, SAD=0, ANG=0),
                gaps=dict(JOY=0.2053, SAD=0.63, ANG=0), raw_error=0.278433, error=0.278433,
                valence=0.4123, arousal=0.3994, smoothing_cutoff=0.15, threshold=0.3, stored=None,
                sources=[], current_weight=0.2, before=dict(valence=0.3, mood=0.2, arousal=0.3994),
                after=dict(label="JOY", valence=0.41, arousal=0.93, mood=0.39),
            ),
        ))
        self.session.report("baby", "떠올려 볼게요.")
        page = self.page
        page.click("#thread button")
        page.locator(".inference > summary").click()
        expect(page.get_by_role("row", name="듣기 전 예측 0.37 0.63 0")).to_be_visible()
        expect(page.get_by_role("row", name="들은 뒤 반응 0.1647 0 0")).to_be_visible()
        expect(page.get_by_text("(0.2053 + 0.63 + 0) ÷ 3 ≈ 0.2784")).to_be_visible()
        expect(page.get_by_text("사건 없이 20% + 사건과 함께 80%")).to_be_visible()
        page.get_by_text("정서 기억 0건과 계산 과정").click()
        expect(page.get_by_text("기분 0.2 → 0.39", exact=False)).to_be_visible()
        expect(page.locator(".inference")).to_contain_text("qwen2.5:14b")
        expect(page.locator(".forecast")).to_contain_text("다음 말을 들을 때의 정서 예측")
        expect(page.locator(".forecast")).to_contain_text("슬픔 0.61")

    def test_selected_model_tracks_screen_changes_and_reconnect(self):
        body = dict(asleep=False, sleep_source="")
        self.session.report("state", dict(body_state=body, eyes_enabled=True, model_info="Qwen 7B",
                                          automatic_model=True, model_label="7B · 14B 미설치"))
        badge = self.page.locator("#modelBadge")
        expect(badge).to_contain_text("14B 미설치")
        badge.press("Enter")
        expect(self.page.locator("#modelInfo")).to_be_focused()
        expect(self.page.locator("#modelInfo")).to_have_text("추론 모델 · Qwen 7B")
        expect(self.page.locator("#modelSlot")).to_have_value("on")
        self.page.click("#refreshModel")
        expect(self.page.locator("#queued")).to_contain_text("설치 모델 확인")
        self.assertEqual(self.session.get_and_clear(), "/모델 확인")
        self.session.report("state", dict(body_state=body, eyes_enabled=False,
                                          model_info="Qwen 14B", model_label="Qwen 14B"))
        expect(self.page.locator("#modelInfo")).to_have_text("추론 모델 · Qwen 14B")
        expect(self.page.locator("#modelSlot")).to_have_value("off")
        self.page.reload()
        expect(badge).to_have_text("Qwen 14B")
        if not self.page.locator("#modelInfo").is_visible():
            badge.click()
        expect(self.page.locator("#modelInfo")).to_have_text("추론 모델 · Qwen 14B")

    def test_live_settings_wait_for_confirmation_and_keep_the_conversation_clear(self):
        self.session.report("controls", controls(None, None, None, None, None)[1])
        body = dict(asleep=False, sleep_source="")
        self.session.report("state", dict(body_state=body, eyes_enabled=False))
        page = self.page
        page.click("#inspect")
        page.click('[data-view="experiment"]')
        expect(page.locator("#fields details[open]")).to_have_count(0)
        page.locator("#fields summary").filter(has_text="수면").click()
        page.get_by_text("20배", exact=True).click()
        recent = page.locator("#fields summary").filter(has_text="최근 생각")
        recent.click()
        count = page.locator("#set-RECENT_STEP_LIMIT")
        count.fill("1.5")
        page.click("#apply")
        expect(count).to_be_focused()
        self.assertIsNone(self.session.requested_settings())
        count.fill("2")
        page.locator("#set-RECENT_ACTIVITY_SECONDS").fill("0")
        recent.click()
        limits = page.locator("#fields summary").filter(has_text="한 작업의 추론 한도")
        limits.click()
        page.locator("#set-MAX_REASONING_CALLS").fill("4")
        page.locator("#set-MAX_TURN_SECONDS").fill("40")
        page.locator("#set-MAX_CALL_TOKENS").fill("512")
        limits.click()
        page.locator("#fields summary").filter(has_text="모델 입력과 대기").click()
        expect(page.locator("#set-NUM_CTX")).to_have_value("0")
        page.locator("#set-NUM_CTX").fill("1024")
        page.click("#apply")
        expect(page.locator("#set-NUM_CTX")).to_be_focused()
        self.assertIsNone(self.session.requested_settings())
        page.locator("#set-NUM_CTX").fill("8192")
        page.locator("#set-REQ_TIMEOUT").fill("90")
        page.locator("#set-COMPRESS_TIMEOUT").fill("60")
        social = page.locator("#fields summary").filter(has_text="교류 선호도")
        social.click()
        field = page.locator("#set-CONTACT_PREFERENCE_IN_PROMPT")
        expect(field).to_be_checked()
        field.press("Space")
        preference = page.locator("#set-CONTACT_PREFERENCE")
        expect(preference).to_have_value("-0.2")
        preference.fill("-1.1")
        page.click("#apply")
        expect(preference).to_be_focused()
        self.assertIsNone(self.session.requested_settings())
        page.get_by_role("button", name="0 중립").click()
        expect(preference).to_have_value("0")
        social.click()
        page.click("#apply")
        expect(page.locator("#settingsNote")).to_contain_text("작업이 끝나면")
        values = self.session.requested_settings()
        self.assertEqual(values, {
            "SLEEP_SPEED": 20, "NUM_CTX": 8192, "REQ_TIMEOUT": 90, "COMPRESS_TIMEOUT": 60,
            "MAX_REASONING_CALLS": 4, "MAX_TURN_SECONDS": 40, "MAX_CALL_TOKENS": 512,
            "RECENT_STEP_LIMIT": 2, "RECENT_ACTIVITY_SECONDS": 0,
            "CONTACT_PREFERENCE": 0, "CONTACT_PREFERENCE_IN_PROMPT": 0,
        })
        self.assertFalse(self.session.interruption(autonomous=False))
        self.session.report("state", dict(body_state=body, eyes_enabled=False, settings=values))
        self.session.report("settings_done", "")
        expect(page.locator("#now-SLEEP_SPEED")).to_contain_text("적용 20")
        expect(page.locator("#fields summary").filter(has_text="수면")).to_contain_text("기본값과 다른 항목 1개")
        expect(page.locator("#fields summary").filter(has_text="모델 입력과 대기")).to_contain_text("기본값과 다른 항목 3개")
        expect(page.locator("#now-NUM_CTX")).to_contain_text("적용 8192")
        expect(limits).to_contain_text("기본값과 다른 항목 3개")
        expect(recent).to_contain_text("2단계 · 시간 제한 없음")
        expect(social).to_contain_text("교류 선호도 · 0 중립 · 가림")
        expect(page.locator("#now-CONTACT_PREFERENCE_IN_PROMPT")).to_contain_text("적용 꺼짐")
        expect(page.locator("#now-CONTACT_PREFERENCE")).to_contain_text("적용 0")
        social.click()
        page.get_by_role("button", name="-1 혼자").click()
        expect(preference).to_have_value("-1")
        page.click("#revert")
        expect(preference).to_have_value("0")
        expect(field).not_to_be_checked()
        page.click("#defaults")
        expect(preference).to_have_value("-0.2")
        expect(field).to_be_checked()
        page.click("#apply")
        expect(page.locator("#settingsNote")).to_contain_text("작업이 끝나면")
        self.assertEqual(self.session.requested_settings(), {})

    def test_preference_preserves_minus_sign_and_returns_to_neutral_without_resetting_other_settings(self):
        self.session.report("controls", controls(None, None, None, None, None)[1])
        state = dict(body_state=dict(asleep=False, sleep_source=""), eyes_enabled=False)
        self.session.report("state", dict(state, settings={"CONTACT_PREFERENCE_IN_PROMPT": 0}))
        page = self.page
        page.set_viewport_size(dict(width=320, height=720))
        page.click("#inspect")
        page.click('[data-view="experiment"]')
        social = page.locator("#fields summary").filter(has_text="교류 선호도")
        social.click()
        field = page.locator("#set-CONTACT_PREFERENCE")
        field.fill("")
        page.click("#apply")
        expect(field).to_be_focused()
        self.assertIsNone(self.session.requested_settings())
        page.keyboard.insert_text("−0.6")
        page.click("#apply")
        settings = self.session.requested_settings()
        self.assertEqual(settings, {"CONTACT_PREFERENCE": -0.6, "CONTACT_PREFERENCE_IN_PROMPT": 0})
        self.session.report("state", dict(state, settings=settings))
        self.session.report("settings_done", "")
        expect(page.locator("#now-CONTACT_PREFERENCE")).to_contain_text("-0.6 혼자")
        expect(social).to_contain_text("-0.6 혼자 · 가림")
        expect(page.locator("#meters")).not_to_contain_text("교류")
        page.get_by_role("button", name="+1 교류").click()
        expect(field).to_have_value("1")
        page.get_by_role("button", name="0 중립").click()
        expect(field).to_have_value("0")
        page.click("#apply")
        settings = self.session.requested_settings()
        self.assertEqual(settings, {"CONTACT_PREFERENCE": 0, "CONTACT_PREFERENCE_IN_PROMPT": 0})
        self.session.report("state", dict(state, settings=settings))
        self.session.report("settings_done", "")
        expect(social).to_contain_text("0 중립 · 가림")
        page.get_by_role("button", name="-0.2 기본").click()
        page.click("#apply")
        self.assertEqual(self.session.requested_settings(), {"CONTACT_PREFERENCE_IN_PROMPT": 0})

    def test_chat_presence_does_not_send_the_draft_or_queue_a_message(self):
        page = self.page
        draft = "아직 보내지 않은 질문"
        with page.expect_response(lambda res: res.url.endswith("/state")
                                  and res.request.post_data_json.get("presence") == "typing") as response:
            page.fill("#message", draft)
        self.assertNotIn(draft, json.dumps(response.value.request.post_data_json, ensure_ascii=False))
        self.assertEqual(self.session.chat_presence(), "typing")
        self.assertFalse(self.session.should_interrupt_idle())
        page.press("#message", "Enter")
        expect(page.locator("#message")).to_have_value("")
        self.assertEqual(self.session.get_and_clear(), draft)
        self.assertEqual(self.session.chat_presence(), "focused")

    def lose_reply_and_reload(self, new_draft: str):
        page = self.page

        def lose_reply(route):
            # 서버는 메시지를 받았지만 탭은 응답을 받지 못하고 다시 열린다.
            page.route("**/state", lambda route: route.abort())
            self.assertTrue(route.fetch().ok)
            route.abort()

        with page.expect_event("requestfailed", predicate=lambda req: req.url.endswith("/action")) as failed:
            page.route("**/action", lose_reply, times=1)
            page.fill("#message", "첫 질문")
            page.press("#message", "Enter")
        self.assertIsNotNone(failed.value.failure)
        if new_draft:
            page.fill("#message", new_draft)
        page.unroute("**/state")
        page.reload()
        expect(page.locator("#message")).to_be_visible()
        expect(page.locator("#message")).to_have_value(new_draft)
        self.assertEqual(self.session.get_and_clear(), "첫 질문")
        self.assertEqual(self.session.get_and_clear(), "")

    def test_reload_clears_accepted_message_after_lost_reply(self):
        self.lose_reply_and_reload("")

    def test_reload_keeps_new_draft_after_lost_reply(self):
        self.lose_reply_and_reload("다음 질문")

    def test_trace_distinguishes_a_dream_seed_and_an_earlier_tool_from_new_searches(self):
        self.session.report("activity", "thought")
        self.session.report("seed", dict(origin="dream", source_ids=["hot:42"], excerpt="우산", cue=""))
        earlier = "우산을 챙기자. " * 70 + "<b>비가 올 거야.</b>"
        self.session.report("inference", dict(index=1, status="ok", memories=[], thought=earlier))
        self.session.report("inference", dict(index=2, status="ok", memories=[], thought="날씨를 떠올리자"))
        self.session.report("inference", dict(
            index=3, status="ok", memories=[], thought="우산을 두고 가자", input_time="2026-12-19 23:59:56",
            recent_steps=[dict(index=1, time="2026-12-19 23:59:59", thought=earlier),
                          dict(index=2, time="2026-12-20 00:00:04", thought="날씨를 떠올리자", dream_response="비가 와요.")],
            contact_preference_in_prompt=True, contact_preference=0.731,
        ))
        self.session.report("finish", dict(origin="dream", reason="answered", calls=12, seconds=1,
                                           dream_response="비가 와요.\n우산이 날아가요", finish_only_reason="budget"))
        self.session.action(dict(action="send", id="follow", text="계산을 이어 가자"))
        self.session.get_and_clear()
        self.session.report("previous_tool", dict(name="calculate_math", args={"expression": "7 * 12"},
                                                   status="success", result="84"))
        self.page.click("#inspect")
        self.page.click('[data-view="trace"]')
        expect(self.page.locator("#thread")).not_to_contain_text("우산이 날아가요")
        self.page.get_by_text("꿈속에서 한 말", exact=True).click()
        expect(self.page.get_by_text("비가 와요. 우산이 날아가요", exact=True)).to_be_visible()
        expect(self.page.get_by_text("호출 횟수나 토큰 한도 때문에 이번 추론에서 마치도록 요청했어요.",
                                     exact=True)).to_be_visible()
        self.page.get_by_text("꿈의 단서", exact=True).click()
        expect(self.page.get_by_text("hot:42", exact=True)).to_be_visible()
        third = self.page.locator('.inference[data-index="3"]')
        expect(third.locator(".memoryTags")).to_contain_text("앞선 단계 2개")
        third.locator("summary").click()
        expect(third).to_contain_text("+0.731 교류 · 추론에 전달")
        expect(third).to_contain_text("2026-12-19 23:59:56")
        history = third.get_by_role("button", name="앞선 단계 보기")
        history.click()
        expect(self.page.locator("#readerTitle")).to_have_text("추론 3에 보낸 앞선 단계")
        expect(self.page.locator("#readerBody b")).to_have_text([
            "2026-12-19 23:59:59 · 추론 1 · 더 생각하기", "2026-12-20 00:00:04 · 추론 2", "속생각", "꿈속에서 한 말",
        ])
        expect(self.page.locator("#readerBody")).to_contain_text("비가 와요.")
        expect(self.page.locator("#readerBody")).to_contain_text(earlier)
        expect(self.page.locator("#readerBody")).to_contain_text("날씨를 떠올리자")
        expect(self.page.locator("#readerBody")).not_to_contain_text("우산을 두고 가자")
        self.page.keyboard.press("Escape")
        expect(history).to_be_focused()
        self.page.get_by_text("이전 작업에서 넘겨받은 결과", exact=False).first.click()
        expect(self.page.get_by_text("7 * 12", exact=True)).to_be_visible()
        expect(self.page.get_by_text("84", exact=True)).to_be_visible()
        expect(self.page.locator("#events")).not_to_contain_text("기억 0건")

    def test_trace_pairs_each_input_and_result_even_when_thoughts_are_hidden(self):
        calculation = dict(name="calculate_math", args={"expression": "5 - 1"}, status="success", result="4")
        self.session.report("inference", dict(index=5, status="ok", memories=[], recent_steps=[
            dict(index=1, end_index=2, tool_result=calculation),
            dict(index=3, thought="지난 조건이 궁금하다", lookup=dict(query="지난 조건", status="empty")),
            dict(index=4, thought="새 식을 확인하자", tool_result=dict(
                name="calculate_math", args={"expression": "6 / 2"}, status="completed", result="3")),
        ]))
        self.session.report("stopped", dict(reason="interrupted", interruption="cancel", tools=[
            calculation, calculation, dict(name="calculate_math", status="blocked"),
        ]))
        expect(self.page.locator("#thread")).to_contain_text("계산기 · 실행 완료 2회")
        expect(self.page.locator("#thread")).to_contain_text("계산기 · 미실행")
        self.page.click("#thread button")
        expect(self.page.locator(".memoryTags")).to_contain_text("앞선 단계 4개")
        self.page.locator(".inference summary").click()
        self.page.get_by_role("button", name="앞선 단계 보기").click()
        expect(self.page.locator("#readerBody > .value > b")).to_have_text(["추론 1~2", "추론 3", "추론 4"])
        rows = self.page.locator("#readerBody > .value > .value")
        expect(rows.nth(0)).not_to_contain_text("속생각")
        for index, labels in enumerate([
            ("계산기 · 실행 완료", "5 - 1", "4"),
            ("지난 조건이 궁금하다", "기억 추가 조회 · 결과 없음", "지난 조건"),
            ("새 식을 확인하자", "계산기 · 실행 완료", "6 / 2", "3"),
        ]):
            for label in labels:
                expect(rows.nth(index).get_by_text(label, exact=True)).to_be_visible()

    def test_digest_distinguishes_candidates_from_completed_archives(self):
        self.session.report("activity", "digest")
        self.session.report("digest_result", dict(scanned=30, candidates=3, changed=0))
        self.session.report("activity", "digest")
        self.session.report("digest_result", dict(
            resumed=True, source_ids=["a", "b"], id="mem_retry", archive_excerpt="이미 저장한 요약",
        ))
        self.session.report("activity", "digest")
        self.session.report("digest_result", dict(
            scanned=31, candidates=4, changed=3, source_ids=["a", "b", "c"], id="mem_group",
            archive_excerpt="새 단위는 <원>이다.",
        ))
        page = self.page
        page.click("#inspect")
        page.click('[data-view="trace"]')
        page.get_by_text("기억 정리 · 새로 보관한 기억 없음", exact=True).click()
        pending = page.locator("#events section").filter(has_text="새로 보관한 기억 없음")
        expect(pending.get_by_text("3", exact=True)).to_be_visible()
        page.get_by_text("기억 정리 · 중단된 보관 마무리", exact=True).click()
        expect(page.get_by_text("이미 저장한 요약", exact=True)).to_be_visible()
        page.get_by_text("기억 정리 · 3건을 1건으로 요약", exact=True).click()
        expect(page.get_by_text("새 단위는 <원>이다.", exact=True)).to_be_visible()

    def test_review_shows_which_interpretation_and_evidence_survived(self):
        self.session.report("activity", "cold_review")
        self.session.report("cold_review_done", dict(
            status="unchanged", id="mem_old", previous="지난달은 천 원", review="지난달은 천 원",
            evidence_id="mem_today", review_evidence_id="mem_correction",
            original_text="처음 장부를 읽은 사건", original_time="20261101_120000_123456",
            evidence_excerpt="오늘은 인사만 했다", evidence_time="20261210_003209_540230",
            review_evidence_excerpt="지난달 금액은 천 원 단위라고 교정했다",
            review_input="실제로 함께 읽은 원문과 오늘 경험",
        ))
        self.page.click("#inspect")
        self.page.click('[data-view="trace"]')
        self.page.get_by_text("장기기억 재정리 · 유지", exact=True).click()
        for text in ("지난달은 천 원", "오늘은 인사만 했다", "2026-12-10 00:32:09"):
            expect(self.page.get_by_text(text, exact=True)).to_be_visible()
        expect(self.page.locator("#events")).not_to_contain_text("mem_today")
        self.page.get_by_role("button", name="원문과 재정리 근거 보기").click()
        for text in ("처음 장부를 읽은 사건", "지난달 금액은 천 원 단위라고 교정했다",
                     "실제로 함께 읽은 원문과 오늘 경험", "mem_today", "mem_correction"):
            expect(self.page.locator("#readerBody")).to_contain_text(text)

    def test_unchanged_original_has_readable_content_without_an_interpretation(self):
        self.session.report("activity", "cold_review")
        self.session.report("cold_review_done", dict(
            status="unchanged", id="mem_old", previous="", review="", evidence_id="mem_new",
            original_text="화면은 꺼져 있었다. 맥북에 <b>귀여운 이름</b>을 지었다", original_time="20260527_050733_693001",
            original_excerpt="맥북에 <b>귀여운 이름</b>을 지었다",
            evidence_excerpt="화면은 꺼져 있었다. 안녕 baby!", evidence_time="20261210_003209_540230",
            evidence_summary="안녕 baby!",
            review_input="과거 별명과 오늘 인사를 함께 읽었다",
        ))
        page = self.page
        page.click("#inspect")
        page.click('[data-view="trace"]')
        expect(page.get_by_text("맥북에 <b>귀여운 이름</b>을 지었다", exact=True)).to_be_visible()
        expect(page.get_by_text("2026-05-27 05:07:33", exact=True)).to_be_visible()
        page.get_by_text("장기기억 재정리 · 유지", exact=True).click()
        expect(page.get_by_text("안녕 baby!", exact=True)).to_be_visible()
        expect(page.locator("#events")).not_to_contain_text("화면은 꺼져 있었다.")
        page.get_by_role("button", name="원문과 재정리 근거 보기").click()
        expect(page.locator("#readerBody")).to_contain_text("화면은 꺼져 있었다. 맥북에 <b>귀여운 이름</b>을 지었다")
        expect(page.locator("#readerBody")).to_contain_text("화면은 꺼져 있었다. 안녕 baby!")
        expect(page.locator("#readerBody")).to_contain_text("과거 별명과 오늘 인사를 함께 읽었다")
        expect(page.locator("#readerBody b").get_by_text("귀여운 이름", exact=True)).to_have_count(0)

    def test_step_state_arrives_after_the_note_without_replacing_the_open_reader(self):
        page = self.page
        self.session.report("user", "한 번 더 생각해 봐")
        self.session.report("inference", dict(index=1, status="ok", memories=[], thought="기억을 다시 해석하자"))
        page.click("#inspect")
        page.click('[data-view="trace"]')
        first = page.locator('.inference[data-index="1"]')
        first.locator("summary").click()
        expect(first.get_by_role("button", name="상태 변화 보기")).to_have_count(0)
        self.session.report("thought_assessment", dict(
            index=1, assessment=dict(
                kind="internal", allow_learning=False, learning_reason="internal",
                before=dict(valence=0.1, arousal=0.4, mood=-0.2),
                after=dict(valence=0.25, arousal=0.5, mood=0.1),
                expected=dict(JOY=0.04, SAD=0, ANG=0), estimate=dict(JOY=0, SAD=0.72, ANG=0.48),
                gaps=dict(JOY=0.04, SAD=0.72, ANG=0.48), raw_error=0.4133333, error=0.4133333,
                threshold=0.3, smoothing_cutoff=0.15, sources=[],
            ),
            body_before=dict(fatigue=0.3, thought_readiness=0.7),
            body_after=dict(fatigue=0.32, thought_readiness=0.68), burden_before=0.1, burden=0.2,
        ))
        button = first.get_by_role("button", name="상태 변화 보기")
        button.click()
        expect(page.get_by_role("row", name="유쾌도 0.1 0.25", exact=True)).to_be_visible()
        expect(page.get_by_role("row", name="모델이 보고한 부담 0.10 0.20", exact=True)).to_be_visible()
        expect(page.get_by_role("row", name="피로 0.3 0.32", exact=True)).to_be_visible()
        expect(page.locator("#readerBody")).to_contain_text("내부 정서 차이 0.4133")
        expect(page.locator("#readerBody")).to_contain_text("새 외부 경험으로 정서 기억에 저장하지 않아요")
        expect(page.locator("#readerBody")).not_to_contain_text("문턱")
        page.get_by_text("정서 계산과 검색 근거", exact=True).click()
        expect(page.get_by_role("row", name="생각 직전 정서 0.04 0 0", exact=True)).to_be_visible()
        page.set_viewport_size(dict(width=320, height=780))
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 320)
        self.session.report("inference", dict(index=2, status="ok", memories=[], thought=""))
        self.session.report("thought_assessment", dict(
            index=2, assessment={}, skipped="no_thought",
            body_before=dict(fatigue=0.32), body_after=dict(fatigue=0.34), burden_before=0.2, burden=0.1,
        ))
        expect(page.locator('.inference[data-index="2"] .thoughtState')).to_have_count(1)
        expect(page.locator("#readerTitle")).to_have_text("추론 1 · 상태 변화")
        expect(page.get_by_role("row", name="피로 0.3 0.32", exact=True)).to_be_visible()
        page.keyboard.press("Escape")
        expect(button).to_be_focused()
        second = page.locator('.inference[data-index="2"]')
        second.locator("summary").click()
        second.get_by_role("button", name="상태 변화 보기").click()
        expect(page.locator("#readerBody")).to_contain_text("새 속생각이 없어")
        expect(page.locator("#readerBody")).not_to_contain_text("내부 정서 차이")
        page.keyboard.press("Escape")
        page.reload()
        page.click("#inspect")
        page.click('[data-view="trace"]')
        expect(page.locator(".thoughtState")).to_have_count(2)

    def test_empty_emotion_assessment_does_not_break_later_activity(self):
        self.session.report("user", "입력")
        self.session.report("inference", dict(
            index=1, status="ok", memories=[], thought="다시 보자",
            assessment=dict(learning_reason="no_input", expected=dict(JOY=1, SAD=0, ANG=0), error=None),
        ))
        self.session.report("thought_assessment", dict(
            index=1, assessment=dict(learning_reason="no_input", before={}, after={}, error=None),
            body_before=dict(fatigue=0.2), body_after=dict(fatigue=0.21),
        ))
        self.session.report("inference", dict(index=2, status="ok", memories=[], thought="다음 생각"))
        page = self.page
        page.click("#inspect")
        page.click('[data-view="trace"]')
        first = page.locator('.inference[data-index="1"]')
        expect(first.locator("summary")).to_contain_text("정서 평가 없음")
        first.locator("summary").click()
        expect(first).to_contain_text("정서 평가에 사용할 내용이 없어")
        first.get_by_role("button", name="상태 변화 보기").click()
        expect(page.locator("#readerBody")).to_contain_text("정서 평가에 사용할 내용이 없어")
        expect(page.locator("#readerBody")).not_to_contain_text("내부 정서 차이")
        page.keyboard.press("Escape")
        expect(page.locator('.inference[data-index="2"]')).to_contain_text("다음 생각")

    def test_failed_thought_assessment_preserves_costs_without_inventing_a_zero_error(self):
        self.session.report("user", "생각해 봐")
        self.session.report("inference", dict(index=1, status="ok", memories=[], thought="다시 해석하자"))
        self.session.report("thought_assessment", dict(
            index=1, assessment=dict(kind="internal", learning_reason="failed", failure="정서 기억 읽기 실패"),
            body_before=dict(fatigue=0.3), body_after=dict(fatigue=0.31), burden_before=0.1, burden=0.2,
        ))
        page = self.page
        page.click("#inspect")
        page.click('[data-view="trace"]')
        page.locator(".inference > summary").click()
        page.get_by_role("button", name="상태 변화 보기").click()
        expect(page.locator("#readerBody")).to_contain_text("정서 기억 읽기 실패")
        expect(page.get_by_role("row", name="피로 0.3 0.31", exact=True)).to_be_visible()
        expect(page.locator("#readerBody")).not_to_contain_text("내부 정서 차이")

    def test_quiet_turn_links_to_the_records_used_before_the_notepad_changed(self):
        self.session.report("user", "가람의 단위는?")
        earlier = dict(origin="recall", time="2026-12-20 14:05:23", end_time="2026-12-20 14:05:27",
                       index=3, end_index=4, thought="본표와 부록",
                       unsent_draft="단위가 달라요", ended_by="input")
        self.session.report("inference", dict(
            index=1, status="ok", memories=[],
            burden=0.37, prediction=dict(JOY=0, SAD=0, ANG=0),
            recent_count=1, context_sources=["recent", "activity", "facts"], initial_context=dict(
                recent="지난 교정", facts="가람은 천 원", cue="", experience={},
                activity=[dict(origin="recall", time="14:05:00", index=2, thought="첫 단서"), earlier],
            ),
        ))
        self.session.report("tool", dict(name="write_fact", status="success", args={}, result="가람은 원"))
        self.session.report("inference", dict(index=2, status="ok", memories=[], finish_only_reason="rest",
                                              recent_count=1, context_sources=["recent", "activity", "facts"],
                                              earlier_activity=[earlier], prediction_target="user", prediction_issue="omitted"))
        self.session.report("quiet", "이번에는 답하지 않았어요.")
        self.page.click("#thread button")
        self.page.get_by_text("추론 1", exact=True).click()
        self.page.get_by_text("추론 2", exact=True).click()
        expect(self.page.locator('.inference[data-index="2"] .memoryTags')).to_contain_text("사실 수첩")
        expect(self.page.get_by_text("0.37", exact=True)).to_be_visible()
        expect(self.page.get_by_text("모델이 예측 항목을 생략했어요.", exact=True)).to_be_visible()
        expect(self.page.get_by_text("더 생각할 여력이 부족", exact=False)).to_be_visible()
        expect(self.page.get_by_text("이번 추론에 포함된 사건 기억·일기·메모 0건", exact=True)).to_be_visible()
        self.page.get_by_text("시작할 때 보낸 수첩과 단서", exact=True).click()
        expect(self.page.get_by_text("가람은 천 원", exact=True)).to_be_visible()
        second = self.page.locator('.inference[data-index="2"]')
        expect(second.locator(".memoryTags")).to_contain_text("최근 대화 1건")
        second.get_by_role("button", name="최근 대화 보기").click()
        expect(self.page.locator("#readerTitle")).to_have_text("추론 2에 보낸 최근 대화 1건")
        expect(self.page.locator("#readerBody")).to_have_text("지난 교정")
        self.page.press("#reader", "Escape")
        expect(self.page.locator('.inference[data-index="1"] .memoryTags')).to_contain_text("이전 활동 3건")
        expect(second.locator(".memoryTags")).to_contain_text("이전 활동 2건")
        second.get_by_role("button", name="이전 활동 보기").click()
        expect(self.page.locator("#readerBody")).not_to_contain_text("첫 단서")
        expect(self.page.get_by_text("2026-12-20 14:05:23 ~ 14:05:27 · 회상 · 추론 3~4", exact=True)).to_be_visible()
        expect(self.page.get_by_text("본표와 부록", exact=True)).to_be_visible()
        expect(self.page.get_by_text("단위가 달라요", exact=True)).to_be_visible()
        expect(self.page.locator("#thread")).not_to_contain_text("단위가 달라요")

    def test_follow_live_notes_and_read_long_evidence_while_the_next_step_runs(self):
        page = self.page
        self.session.action(dict(action="send", id="ask", text="다시 생각해 봐"))
        self.session.report("user", self.session.get_and_clear())
        self.session.report("reasoning", 1)
        expect(page.locator("#activity")).to_contain_text("추론 1 진행 중")
        self.session.report("inference", dict(
            index=1, status="ok", seconds=1.2, thought="단위를 다시 확인하자", continue_thinking=True,
            prediction=dict(JOY=0, SAD=0, ANG=0), burden=0,
            memories=[dict(text="첫 기록\n" * 100 + "<b>마지막 단서</b>")],
        ))
        self.session.report("baby", "단위를 볼게요.")
        self.session.report("reasoning", 2)
        page.reload()
        expect(page.locator("#thread .baby .bubble")).to_have_text(["단위를 볼게요."])
        expect(page.locator("#cancel")).to_be_visible()
        page.click("#liveTrace")
        expect(page.locator("#stepTime")).to_contain_text("추론 2 진행 중")
        expect(page.locator("#events summary")).to_contain_text("단위를 다시 확인하자")
        page.click("#events summary")
        expect(page.locator("#events")).to_contain_text("기쁨 0 · 슬픔 0 · 분노 0")
        button = page.get_by_role("button", name="사건 기억·일기·메모 1건 보기")
        button.click()
        expect(page.locator("#readerBody")).to_contain_text("<b>마지막 단서</b>")
        page.locator("#readerBody").evaluate("e => e.scrollTop = e.scrollHeight")
        self.session.report("inference", dict(index=2, status="ok", thought="원으로 옮기자", memories=[],
                                              recent_steps=[dict(index=1, spoken="단위를 볼게요.")]))
        self.session.report("baby", "원이에요.")
        self.session.report("finish", dict(origin="user", reason="budget", calls=2, seconds=3.4))
        expect(page.locator(".outcome")).to_contain_text("추론 2회 · 3.4초")
        self.assertGreater(page.locator("#readerBody").evaluate("e => e.scrollTop"), 0)
        page.keyboard.press("Escape")
        expect(button).to_be_focused()
        expect(page.locator("#liveStep")).to_be_hidden()
        expect(page.locator("#events")).to_contain_text("원으로 옮기자")
        expect(page.locator("#thread")).not_to_contain_text("단위를 다시 확인하자")
        expect(page.locator("#thread .baby .bubble")).to_have_text(["단위를 볼게요.", "원이에요."])
        page.locator('.inference[data-index="2"] summary').click()
        page.get_by_role("button", name="앞선 단계 보기").click()
        expect(page.locator("#readerBody")).to_contain_text("Baby가 한 말")
        expect(page.locator("#readerBody")).to_contain_text("단위를 볼게요.")

    def test_queued_input_starts_a_separate_turn_after_recall(self):
        page = self.page
        self.session.report("activity", "thought")
        self.session.report("reasoning", 4)
        expect(page.locator("#activity")).to_contain_text("추론 4 진행 중")
        page.fill("#message", "얼마야?")
        page.press("#message", "Enter")
        expect(page.locator("#queued")).to_contain_text("대기 1건 · 얼마야?")
        zero = dict(JOY=0, SAD=0, ANG=0)
        self.session.report("inference", dict(
            index=4, status="ok", origin="recall", memories=[], recent_count=0, omitted_recent=[1],
            assessment=dict(kind="internal", expected=zero, estimate=zero, valence=0, arousal=0,
                            stored=None, error=0, raw_error=0, gaps=zero, sources=[], threshold=0.3,
                            smoothing_cutoff=0.15, after=dict(label="고요", valence=0, arousal=0, mood=0)),
        ))
        self.session.report("finish", dict(origin="recall", reason="interrupted", interruption="input", calls=4, seconds=7))
        expect(page.locator("#cancel")).to_be_hidden()
        self.assertTrue(self.session.wait(0))
        self.session.report("user", self.session.get_and_clear())
        self.session.report("reasoning", 1)
        expect(page.locator("#queued")).to_be_empty()
        expect(page.locator("#cancel")).to_be_visible()
        page.click("#liveTrace")
        expect(page.locator("#stepTime")).to_contain_text("작업 2 · 추론 1 진행 중")
        expect(page.locator("#latestStep")).to_be_hidden()
        expect(page.locator("#turn-1 .outcome")).to_contain_text("새 입력")
        page.click("#turn-1 .inference > summary")
        first = page.locator("#turn-1 .inference")
        expect(first.locator(".memoryTags")).to_contain_text("최근 대화 0건")
        expect(first.get_by_role("button", name="최근 대화 보기")).to_have_count(0)
        expect(first).to_contain_text("첫 질문까지")
        expect(first).to_contain_text("내부 정서 차이")
        expect(first).to_contain_text("새 외부 경험으로 학습하지 않아요")
        expect(first).not_to_contain_text("예측 오차")
        self.session.report("inference", dict(index=1, status="ok", origin="user", memories=[]))
        self.session.report("finish", dict(origin="user", reason="answered", calls=1, seconds=1))
        expect(page.locator("#turn-2 .turn")).to_contain_text("얼마야?")
        expect(page.locator("#turn-2 .outcome")).to_contain_text("추론 1회")
        expect(page.locator("#turn-1 .inference")).to_have_count(1)

    def test_stop_from_narrow_activity_view_before_first_note(self):
        self.session.action(dict(action="send", id="ask", text="잠깐"))
        self.session.report("user", self.session.get_and_clear())
        self.session.report("reasoning", 1)
        self.page.click("#liveTrace")
        expect(self.page.locator("#stepTime")).to_contain_text("추론 1 진행 중")
        self.page.click("#stopStep")
        expect(self.page.locator("#stopStep")).to_have_text("중단 요청됨")
        self.assertTrue(self.session.cancellation_requested())
        self.session.report("finish", dict(origin="user", reason="interrupted", interruption="cancel", calls=1, seconds=7))
        self.session.report("stopped", dict(reason="interrupted", interruption="cancel", tools=[]))
        expect(self.page.locator("#turn-1 .outcome")).to_contain_text("중단 요청")
        expect(self.page.locator("#thread")).to_contain_text("중단 요청")

    def test_failure_during_chat_explains_how_to_release_the_running_app(self):
        self.session.report("user", "진행 중이던 질문")
        with self.session._condition:
            self.session.phase = "failed"
            self.session.problem = "저장 실패"
        expect(self.page.locator("#warning")).to_contain_text("종료")
        expect(self.page.locator("#warning")).to_contain_text("다시 실행")
        expect(self.page.locator("#quit")).to_be_enabled()

    def test_error_opens_the_failed_step_for_this_message(self):
        self.session.report("user", "질문")
        self.session.report("inference", dict(index=1, status="error", error="model missing", memories=[]))
        self.session.report("stopped", dict(reason="error", tools=[]))
        self.page.click("#thread button")
        expect(self.page.get_by_text("model missing", exact=True)).to_be_visible()
        self.session.report("stopped", dict(reason="invalid", detail="답변(response)에 null", tools=[]))
        expect(self.page.locator("#thread")).to_contain_text("답변(response)에 null")

    def test_reading_position_survives_new_activity_in_side_view(self):
        page = self.page
        for i in range(25):
            self.session.report("baby", f"{i}번째 메시지")
        expect(page.locator(".msg")).to_have_count(25)
        thread = page.locator("#thread")
        thread.evaluate("el => el.scrollTop = 110")
        page.click("#inspect")
        self.session.report("baby", "새 답변")
        expect(page.locator(".msg")).to_have_count(26)
        page.click("#inspect")
        self.assertEqual(thread.evaluate("el => el.scrollTop"), 110)
        page.click("#latest")
        self.assertLessEqual(thread.evaluate("el => el.scrollHeight - el.scrollTop - el.clientHeight"), 1)

    def test_bad_refresh_preserves_readable_records(self):
        page = self.page
        facts = Path("facts.json")
        facts.write_text(json.dumps({"이름": "민수"}), encoding="utf-8")
        page.click("#inspect")
        page.click('[data-view="memory"]')
        page.select_option("#category", "facts")
        expect(page.locator("#rows")).to_contain_text("민수")
        facts.write_text("{", encoding="utf-8")
        page.click("#refresh")
        expect(page.locator("#count")).to_contain_text("이전")
        expect(page.locator("#rows")).to_contain_text("민수")
