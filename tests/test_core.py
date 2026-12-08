import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from src.core import chunk_text, load_passages, LocalRetriever, Passage, build_prompt

class RetrievalTests(unittest.TestCase):
    def test_chunking_with_overlap(self):
        self.assertEqual(chunk_text('a b c d e', max_words=3, overlap_words=1), ['a b c', 'c d e', 'e'])

    def test_retrieves_relevant_source(self):
        retriever = LocalRetriever([
            Passage('a.txt', 1, 'Weekly operational risk and mitigation owners.'),
            Passage('b.txt', 1, 'Cooking pasta with tomato sauce.')
        ])
        result = retriever.search('operational risk mitigation')
        self.assertEqual(result[0].passage.source, 'a.txt')

    def test_no_evidence(self):
        retriever = LocalRetriever([Passage('x.txt', 1, 'Wind and weather observations.')])
        self.assertEqual(retriever.search('blockchain transactions'), [])

    def test_load_files(self):
        with TemporaryDirectory() as tmp:
            Path(tmp, 'hello.md').write_text('A small example about mobility demand.', encoding='utf-8')
            self.assertEqual(load_passages(tmp)[0].source, 'hello.md')

    def test_prompt_contains_attribution(self):
        retriever = LocalRetriever([Passage('a.txt', 1, 'Capacity planning.')])
        text = build_prompt('capacity?', retriever.search('capacity'))
        self.assertIn('a.txt', text)
        self.assertIn('untrusted', text)

if __name__ == '__main__':
    unittest.main()
