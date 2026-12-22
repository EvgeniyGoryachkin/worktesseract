import unittest

from api_client import APIClient


class FakeOcr:
    """Заглушка OCR: возвращает заранее заданный текст."""

    def __init__(self, text):
        self.text = text

    def extract_text(self, pdf_bytes, file_name):
        return self.text


class ProcessAllFilesTests(unittest.TestCase):
    """Очередь API: чертёж без ТТ должен помечаться просмотренным.

    Сервер отдаёт объекты с first_attribute_id = false и считает объект
    обработанным только после send_content (он ставит true). Если ТТ не
    найдены и отправка пропускается, объект возвращается в очередь навсегда.
    """

    def _client(self, ocr_text):
        client = APIClient(username="u", password="p",
                           ocr_processor=FakeOcr(ocr_text), is_production=True)
        client.files = [{"obj_id": 7, "blob_id": "b", "file_name": "d.dwg.pdf"}]
        client.get_file = lambda *a, **kw: b"%PDF-1.4"
        sent = []
        client.send_content = lambda url, obj_id, text: sent.append((obj_id, text)) or True
        self.sent = sent
        return client

    def test_empty_text_marks_object_viewed(self):
        client = self._client("   \n")
        client.process_all_files("d/{obj_id}/{blob_id}", "s/{obj_id}")
        self.assertEqual(self.sent, [(7, [""])])

    def test_text_is_sent_as_single_block(self):
        client = self._client("1 Размеры для справок.")
        client.process_all_files("d/{obj_id}/{blob_id}", "s/{obj_id}")
        self.assertEqual(self.sent, [(7, ["1 Размеры для справок."])])

    def test_test_mode_does_not_mark_objects(self):
        client = self._client("")
        client.is_production = False
        client.process_all_files("d/{obj_id}/{blob_id}", "s/{obj_id}")
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
