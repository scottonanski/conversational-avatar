import threading
import unittest
from unittest.mock import patch

from app.chat import ChatSession


class SegmentationTests(unittest.TestCase):
    def segments(self, chunks):
        chat = ChatSession(backend="ollama", system="test")
        with patch.object(chat, "stream_text", return_value=iter(chunks)):
            return list(chat.sentences("prompt", threading.Event()))

    def test_first_clause_then_complete_sentences(self):
        self.assertEqual(self.segments([
            "The rain slowly soaks into the soil, ",
            "helping flowers grow. ", "It also fills the streams. ",
        ]), ["The rain slowly soaks into the soil,", "helping flowers grow. It also fills the streams."])

    def test_short_clause_and_decimal_stay_together(self):
        self.assertEqual(self.segments(["Well, this takes 2.5 seconds to finish. "]),
                         ["Well, this takes 2.5 seconds to finish."])
