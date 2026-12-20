"""기억의 검색 표현과 장기 정리를 원본과 분리해 비교하는 실험 도구."""

from __future__ import annotations

import argparse
from contextlib import chdir
import os
import shutil
import stat
from pathlib import Path

from embedding_input import embedding_mode, encode_search_inputs, search_input, token_count
from interaction import single_runtime
from model_loading import load_embedding_model
from web.archive import EXPERIMENT, FILES, check_component, copy_directory, inspect_databases, recover


STATE_PATHS = tuple(FILES[key] for key in EXPERIMENT if key in FILES)
BATCH_SIZE = 32


def episode_folder(source: Path) -> Path:
    folder = source / FILES["episodes"]
    if not (folder / "chroma.sqlite3").is_file():
        raise ValueError("사건 기억 DB가 없어요. 사건 기억을 저장하거나 복원한 실행 폴더에서 다시 시도해 주세요.")
    return folder


def copy_state(source: Path, target: Path) -> None:
    """원래 실행 폴더나 그 하위가 아닌 새 폴더에만 복제합니다."""
    source, target = source.resolve(), target.resolve()
    if target == source or target.is_relative_to(source):
        raise ValueError("원본과 다른 새 폴더를 지정하세요. 예: ../baby-memory-test")
    episode_folder(source)
    try:
        target.mkdir(parents=True, exist_ok=False, mode=0o700)
    except FileExistsError as error:
        raise ValueError(f"이미 있는 경로입니다. --copy-to에 새 폴더 이름을 지정하세요. {target}") from error
    except NotADirectoryError as error:
        raise ValueError(f"사본을 만들 위치가 폴더인지 확인하세요. {target.parent}") from error
    try:
        for name in STATE_PATHS:
            origin = source / name
            check_component(origin)
            try:
                mode = origin.stat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode):
                copy_directory(origin, target / name)
            elif stat.S_ISREG(mode):
                shutil.copy2(origin, target / name)
            else:
                raise OSError(f"복사할 수 없는 상태 파일입니다. {origin}")
    except (OSError, ValueError):
        # 방금 만든 실험 폴더만 치웁니다. 부분 복사본을 정상 상태처럼 열지 않게 합니다.
        shutil.rmtree(target, ignore_errors=True)
        raise


def collections():
    from web.diagnostics import existing_collection

    for name in ("hot_episodic", "cold_archive"):
        collection = existing_collection("./memory_db", name)
        if collection is None:
            raise ValueError("사건 기억 DB를 찾지 못했습니다.")
        yield name, collection


def reindex(encoder, *, apply: bool = False) -> None:
    """입력 한도를 보고, 복제본에서는 파생 벡터만 다시 계산합니다."""
    tokenizer = encoder.tokenizer
    limit = encoder.max_seq_length
    for name, collection in collections():
        scan_ids = collection.get(include=[])["ids"]
        total, overflow, changed = len(scan_ids), 0, 0
        split = chunks = 0
        for offset in range(0, total, BATCH_SIZE):
            batch_ids = scan_ids[offset:offset + BATCH_SIZE]
            rows = collection.get(ids=batch_ids, include=["documents", "metadatas"])
            if set(rows["ids"]) != set(batch_ids):
                raise RuntimeError("조회 중 기억 목록이 달라졌습니다. 실험을 중단합니다.")
            documents = rows["documents"]
            ids = rows["ids"]
            prepared = [search_input(encoder, doc) for doc in documents]
            overflow += sum(token_count(tokenizer, doc) > limit for doc in documents)
            changed += sum(doc != item.view for doc, item in zip(documents, prepared, strict=True))
            split += sum(len(item.parts) > 1 for item in prepared)
            chunks += sum(len(item.parts) for item in prepared)
            if apply and ids:
                if any(not item.view.strip() for item in prepared):
                    raise ValueError("검색 표현이 비어 있는 기억이 있습니다. 해당 묶음은 변경하지 않습니다.")
                metadata = [
                    dict(meta or {}, **item.metadata())
                    for meta, item in zip(rows["metadatas"], prepared, strict=True)
                ]
                collection.update(ids=ids, embeddings=encode_search_inputs(encoder, prepared), metadatas=metadata)
                verified = collection.get(ids=ids, include=["documents"])
                if dict(zip(verified["ids"], verified["documents"], strict=True)) != dict(zip(ids, documents, strict=True)):
                    raise RuntimeError("복제본의 기억 원문이 달라졌습니다. 실험을 중단합니다.")
        print(f"{name}: {total}건 / 원문 입력 한도 초과 {overflow}건 / 검색 문구 변경 {changed}건 "
              f"/ 분할 {split}건 / 전체 임베딩 입력 {chunks}개")
    print(f"임베딩 입력 한도 {limit}토큰 · 표현 방식 {embedding_mode()}")


def consolidate(encoder, ids: list[str]) -> None:
    """사람이 고른 관련 장기기억을 복제본에서 한 묶음으로 정리합니다."""
    from memory import MemoryManager
    from reasoning import ReasoningEngine

    if len(set(ids)) != len(ids) or not 2 <= len(ids) <= MemoryManager.ARCHIVE_CHUNK_SIZE:
        raise ValueError("서로 다른 관련 장기기억 ID를 2~7개 지정하세요.")
    manager = MemoryManager(encoder=encoder)
    rows = manager.cold_storage.get(ids=ids, include=["documents", "metadatas"])
    by_id = dict(zip(rows["ids"], zip(rows["documents"], rows["metadatas"], strict=True), strict=True))
    if set(by_id) != set(ids):
        raise ValueError("장기기억에 없는 ID가 있습니다.")
    documents = [by_id[key][0] for key in ids]
    metadata = [by_id[key][1] or {} for key in ids]
    if any(not isinstance(doc, str) or manager._is_empty_memory(doc) for doc in documents):
        raise ValueError("내용이 없는 기억은 요약 대상으로 지정할 수 없습니다.")
    if any(meta.get("move_pending") for meta in metadata):
        raise ValueError("장기 보관 이동이 끝나지 않은 기억이 있습니다. 먼저 정상 실행에서 이동을 마치세요.")
    if any(meta.get("review_text") for meta in metadata):
        print("현재 회상 표현이 있는 기록도 원래 보관 내용을 기준으로 정리합니다. 기존 표현은 원본 폴더에 남습니다.")
    if len({manager._memory_source(doc, meta) for doc, meta in zip(documents, metadata, strict=True)}) != 1:
        raise ValueError("꿈과 직접 경험을 한 묶음으로 정리하지 않습니다.")
    seen = set()
    for key, meta in zip(ids, metadata, strict=True):
        roots = set(manager._source_ids(meta) or [key])
        if roots & seen:
            raise ValueError("같은 근거에서 파생된 기억이 겹칩니다. 중복되지 않는 기록을 선택하세요.")
        seen.update(roots)
    engine = ReasoningEngine()
    print(f"추론 모델 · {engine.select_model(vlm_enabled=False)}")
    try:
        summary, meta, new_id = manager._consolidate_memories(
            documents, metadata, engine, source_ids=ids,
        )
    finally:
        warning = engine.release_model(exiting=True)
        if warning:
            print(warning)
    if not summary:
        raise RuntimeError("입력 한도 또는 요약 실패로 정리하지 못했습니다. 복제본의 원문도 유지했습니다.")
    if new_id in ids or manager.cold_storage.get(ids=[new_id], include=[])["ids"]:
        raise ValueError("이미 같은 묶음의 요약이 있습니다.")
    prepared = search_input(encoder, summary)
    if not prepared.view.strip():
        raise ValueError("요약의 검색 표현이 비어 있습니다. 복제본 원문을 유지합니다.")
    manager.cold_storage.upsert(ids=[new_id], documents=[summary], embeddings=encode_search_inputs(encoder, [prepared]),
                                metadatas=[dict(meta, **prepared.metadata())])
    saved = manager.cold_storage.get(ids=[new_id], include=["documents"])
    if saved["ids"] != [new_id] or saved["documents"] != [summary]:
        raise RuntimeError("새 요약 저장을 확인하지 못했습니다. 복제본의 원문을 유지했습니다.")
    manager.cold_storage.delete(ids=ids)
    if manager.cold_storage.get(ids=ids, include=[])["ids"]:
        raise RuntimeError("복제본에서 기존 기록의 정리가 완료되지 않았습니다.")
    print(f"{len(ids)}건 → {new_id}\n{summary}")
    print("원래 실행 폴더의 기록은 그대로입니다. 요약이 유용했는지는 새 질문으로 확인하세요.")


def audit(*, db_root: Path) -> None:
    encoder = load_embedding_model()
    with chdir(db_root):
        reindex(encoder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit", help="현재 기억의 입력 한도를 집계합니다.")
    copy = commands.add_parser("copy", help="기억을 바꾸지 않고 같은 상태에서 비교할 사본을 만듭니다.")
    copy.add_argument("--copy-to", required=True, type=Path)
    index = commands.add_parser("reindex", help="새 복제본의 검색 벡터를 다시 계산합니다.")
    index.add_argument("--copy-to", required=True, type=Path)
    merge = commands.add_parser("consolidate", help="새 복제본에서 관련 장기기억을 정리합니다.")
    merge.add_argument("--copy-to", required=True, type=Path)
    merge.add_argument("--ids", required=True, nargs="+")
    args = parser.parse_args()

    source = Path.cwd()
    app_path = Path(__file__).resolve().with_name("app.py")
    try:
        with single_runtime():
            recover()
            if args.command == "audit":
                inspect_databases([episode_folder(source)], audit)
                return
            target = args.copy_to.resolve()
            copy_state(source, target)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    if args.command != "copy":
        os.chdir(target)
        with single_runtime():
            encoder = load_embedding_model()
            if args.command == "reindex":
                reindex(encoder, apply=True)
            else:
                consolidate(encoder, args.ids)
    print(f"실험용 사본을 만들었습니다. {target}")
    print("사본 폴더로 이동한 뒤 baby_agi 환경에서 아래 명령을 실행하세요.")
    print(f'python "{app_path}"')


if __name__ == "__main__":
    main()
