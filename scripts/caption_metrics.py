"""Corpus BLEU-4 and CIDEr (non-D) metrics from saved predictions."""
from collections import Counter
import math
import re


def tokenize(text):
    return re.findall(r"[a-z0-9]+",text.lower())


def ngrams(words,n):
    return Counter(tuple(words[i:i+n]) for i in range(len(words)-n+1))


def caption_metrics(records):
    pairs=[(tokenize(row["prediction"]),[tokenize(ref) for ref in row["references"]]) for row in records]
    totals=[0]*4
    matches=[0]*4
    length=reference_length=0
    docs=[Counter() for _ in range(4)]
    for pred,refs in pairs:
        length+=len(pred)
        reference_length+=min((len(r) for r in refs),key=lambda n:(abs(n-len(pred)),n))
        for i in range(4):
            candidate=ngrams(pred,i+1)
            max_ref=Counter()
            for ref in refs:
                max_ref |= ngrams(ref,i+1)
            docs[i].update(max_ref.keys())
            totals[i]+=sum(candidate.values())
            matches[i]+=sum((candidate&max_ref).values())
    precision=[m/max(t,1) for m,t in zip(matches,totals)]
    bleu=0.0 if not length or min(precision)==0 else math.exp(min(0,1-reference_length/length)+sum(math.log(p) for p in precision)/4)

    def vector(words,n):
        counts=ngrams(words,n)
        return {k:v*math.log(max(1,len(pairs))/max(1,docs[n-1][k])) for k,v in counts.items()}

    def cosine(a,b):
        numerator=sum(v*b.get(k,0) for k,v in a.items())
        denominator=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
        return numerator/denominator if denominator else 0.0

    cider=0.0
    for pred,refs in pairs:
        for n in range(1,5):
            a=vector(pred,n)
            cider+=sum(cosine(a,vector(ref,n)) for ref in refs)/(4*len(refs))
    return {"bleu4":bleu,"cider":10*cider/max(1,len(pairs))}
