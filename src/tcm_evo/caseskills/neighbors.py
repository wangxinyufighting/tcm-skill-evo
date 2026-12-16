"""Raw case access for comparison arms only."""
from __future__ import annotations

import re


class TextIndex:
    def __init__(self, train):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not train or any(c.split != "train" or not c.text for c in train):
            raise ValueError("only train descriptions may enter RAG")
        self.rows = list(train)
        self.vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2,
                                   preprocessor=clean, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(c.text for c in train).T.tocsr()

    def search(self, text, exclude, n):
        import numpy as np

        sims = (self.vec.transform([text]) @ self.matrix).tocoo()
        order = np.lexsort((sims.col, -sims.data))
        result = []
        for j in order:
            row = self.rows[sims.col[j]]
            if row.cid not in exclude:
                result.append((row, float(sims.data[j])))
                if len(result) == n:
                    break
        return result


def clean(text):
    return re.sub(r"[\W_]+", "", text)
