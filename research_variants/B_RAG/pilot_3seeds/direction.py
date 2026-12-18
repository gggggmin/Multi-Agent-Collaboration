"""Evidence retrieval for revision and nearest-neighbour repair history."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
NAME='B'

def models(out):
    # The scalar simulator has no documents. Do not pretend to simulate retrieval.
    return ()

def tokens(text):
    import re
    return set(re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]',text.lower()))

class Retriever:
    def __init__(self, docs):
        self.docs=docs
        self.encoder=TfidfVectorizer(analyzer='char',ngram_range=(2,4),sublinear_tf=True)
        self.index=self.encoder.fit_transform([r.content for r in docs])
        self.lex=[tokens(r.content) for r in docs]
    def rank(self, module, steps, *, hybrid=True):
        q=' '.join(steps)
        terms=tokens(q)
        scores=(self.index @ self.encoder.transform([q]).T).toarray().ravel()
        ids=[i for i,d in enumerate(self.docs) if d.module==module]
        if hybrid:
            for i in ids:
                overlap=len(terms & self.lex[i])/max(1,len(terms | self.lex[i]))
                scores[i]=0.7*scores[i]+0.3*overlap
        return [self.docs[i] for i in sorted(ids,key=lambda i:-scores[i])]
    def evidence(self, cases, issues, k=3):
        flagged={i.get('test_id') for i in issues}
        return {c['test_id']:[d.to_dict() for d in self.rank(c['module'],c['steps'])[:k]]
                for c in cases if c['test_id'] in flagged}

class Ranker:
    def __init__(self,tasks,vectors,seed):
        text=[t['diagnosis']['category']+' '+t['source'] for t in tasks]
        x=TfidfVectorizer(analyzer='char',ngram_range=(2,4)).fit_transform(text)
        self.sim=0.55*(x @ x.T).toarray()+0.45*np.equal.outer(
            [t['diagnosis']['category'] for t in tasks],[t['diagnosis']['category'] for t in tasks])
        self.history=[]
    def choose(self,pending):
        def score(i):
            nearest=sorted(((self.sim[i,j],y) for j,y in self.history),key=lambda a:-a[0])[:3]
            return (1+sum(w**4*y for w,y in nearest))/(2+sum(w**4 for w,y in nearest))
        return max(pending,key=score)
    def observe(self,i,y):
        self.history.append((i,int(y)))
