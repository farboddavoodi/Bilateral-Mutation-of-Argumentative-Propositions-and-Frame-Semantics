"""CPU-only integrity smoke tests for the published PerSRL data."""
import ast
import unittest

from srl_data import load_persrl


class TestPerSRL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_persrl()
        cls.csv_df = load_persrl(csv_compatible=True)

    def test_counts(self):
        self.assertEqual(self.df.shape, (32729, 3))
        self.assertEqual(self.df.words.nunique(), 19466)
        self.assertEqual(len({t for row in self.df.propBankTags for t in row}), 43)
        self.assertEqual(len({t for row in self.df.frameNetTags for t in row}), 993)

    def test_alignment(self):
        self.assertTrue(all(len(w.split(' ')) == len(p) == len(f)
                            for w, p, f in zip(self.df.words, self.df.propBankTags,
                                               self.df.frameNetTags)))

    def test_csv_compatibility(self):
        self.assertEqual(self.csv_df.shape, self.df.shape)
        for column in ('propBankTags', 'frameNetTags'):
            self.assertTrue(all(ast.literal_eval(a) == b
                                for a, b in zip(self.csv_df[column], self.df[column])))


if __name__ == '__main__':
    unittest.main()

