"""Files written in any language are extracted; only unreadable ones are noise."""

import random

import pytest

from npcpy.memory import knowledge_store
from npcpy.memory.knowledge_store import KnowledgeStore

DOCUMENTS = {
    "english": "# Deploy notes\nThe server restarts every Monday at nine, after the backup has finished.\n",
    "french": "# Déploiement\nLe serveur redémarre chaque lundi à neuf heures, après la sauvegarde complète.\n",
    "russian": "# Заметки\nСервер перезапускается каждый понедельник в девять часов, после резервного копирования.\n",
    "arabic": "# ملاحظات\nيعاد تشغيل الخادم كل يوم اثنين في الساعة التاسعة بعد انتهاء النسخ الاحتياطي للبيانات.\n",
    "hindi": "# नोट्स\nसर्वर हर सोमवार को सुबह नौ बजे फिर से शुरू होता है, जब बैकअप पूरा हो चुका होता है।\n",
    "chinese": "# 部署说明\n" + "服务器每周一上午九点重新启动，备份会在此之前完成。更改端口之前请先询问管理员。\n" * 2,
    "japanese": "# 運用メモ\n" + "サーバーは毎週月曜日の九時に再起動し、バックアップはその前に終わらせる。\n" * 2,
    "korean": "# 배포 기록\n" + "서버는 매주 월요일 아홉 시에 다시 시작하고, 백업은 그 전에 끝낸다.\n" * 2,
}


def _decision(tmp_path, monkeypatch, content: bytes):
    seen = []

    def get_facts(text, **kwargs):
        seen.append(text)
        return [{"statement": "a fact"}]

    monkeypatch.setattr(knowledge_store, "get_facts", get_facts)
    (tmp_path / "notes.md").write_bytes(content)
    store = KnowledgeStore(str(tmp_path))
    store.extract_from_directory()
    return store.load()["scanned_files"]["notes.md"]["decision"], seen


@pytest.mark.parametrize("language", DOCUMENTS)
def test_document_is_extracted_in_any_language(tmp_path, monkeypatch, language):
    text = DOCUMENTS[language]

    decision, seen = _decision(tmp_path, monkeypatch, text.encode("utf-8"))

    assert decision == "extracted"
    assert seen == [text]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(random.Random(0).randbytes(4000), id="random-bytes"),
        pytest.param(DOCUMENTS["english"].encode("utf-16"), id="utf-16"),
    ],
)
def test_unreadable_file_is_still_noise(tmp_path, monkeypatch, content):
    decision, seen = _decision(tmp_path, monkeypatch, content)

    assert decision == "noise"
    assert seen == []
