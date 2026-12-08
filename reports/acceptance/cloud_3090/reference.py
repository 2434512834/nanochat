import collections, random, regex, rustbpe, tiktoken, json
from nanochat.tokenizer.tokenizer import SPLIT_PATTERN
rng = random.Random(42)
pattern = regex.compile(SPLIT_PATTERN)
native = rustbpe.Tokenizer()
def reference(docs, size):
    words = [list(m.group().encode()) for text in docs for m in pattern.finditer(text)]
    tokens = [bytes([i]) for i in range(256)]
    for new_id in range(256, size):
        counts = collections.Counter(pair for word in words for pair in zip(word, word[1:]))
        a,b = min(counts, key=lambda p: (-counts[p], p))
        tokens.append(tokens[a] + tokens[b])
        for i, word in enumerate(words):
            merged = []
            j = 0
            while j < len(word):
                if j+1 < len(word) and word[j] == a and word[j+1] == b:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(word[j])
                    j += 1
            words[i] = merged
    return {token: i for i, token in enumerate(tokens)}
alphabet = 'abc\u4e2d\u6587358!? \r\n'
for i in range(1300):
    docs = ['abcabcabc abcabcabc']
    if i < 1000:
        docs += [''.join(rng.choices(alphabet, k=rng.randrange(2,100))) for _ in range(4)]
    elif i < 1100:
        docs += [''.join(rng.choices(alphabet, k=2000))]
    elif i < 1200:
        docs += [''.join(rng.choices(alphabet, k=50))] * 40
    else:
        docs += [rng.choice('ab') * rng.randrange(20,300), 'ababababab']
    try:
        native.train_from_iterator(iter(docs), 260, buffer_size=4, pattern=SPLIT_PATTERN)
        assert dict(native.get_mergeable_ranks()) == reference(docs, 260)
    except Exception:
        with open('../reference-failure.json','w') as f:
            json.dump({'case':i,'docs':docs},f)
        raise
ranks = dict(native.get_mergeable_ranks())
runtime = tiktoken.Encoding(name='audit',pat_str=SPLIT_PATTERN,mergeable_ranks=ranks,special_tokens={})
texts = ['\u4f60\u597d\uff0c\u4e16\u754c\uff01','\u4f60...\u597d','3.1415926','-123+456','a<=b&&c!=d','Hello,world!','\u4f60\r\n\u597d','\u4f60\u3000\u597d','\u4f60\u00a0\u597d','e\u0301','\U00020bb7\u91ce\u5bb6','\U0001f642\U0001f468\u200d\U0001f4bb','\u7e41\u9ad4\u6f22\u5b57']
for s in texts:
    pieces = pattern.findall(s)
    assert native.pretokenize(s) == pieces
    assert ''.join(pieces).encode() == s.encode()
    ids = native.encode(s)
    assert runtime.encode_ordinary(s) == ids
    assert runtime.decode_bytes(ids) == s.encode()
for source, mem in [(iter(['abcabc']*10),1), (iter(['ab', None]),None)]:
    try:
        native.train_from_iterator(source,260,buffer_size=4,pattern=SPLIT_PATTERN,memory_limit_bytes=mem)
    except (TypeError, ValueError, MemoryError):
        assert dict(native.get_mergeable_ranks()) == ranks
    else:
        raise AssertionError('expected training failure')
print('PASS 1300 reference cases, 13 Unicode fixtures, 2 rollback checks')