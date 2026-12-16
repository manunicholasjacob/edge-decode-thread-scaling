"""Read the tensor table of every GGUF file P17 uses, from the header only.

Remote files: HTTP range reads from Hugging Face (first 8 MB, doubled until the
tensor table parses). Local files: first bytes read from disk. Each file is
identified by the sha256 recorded in P17's data records, matched to the Hugging
Face LFS oid (hf_tree.txt). Prints one JSON line per file. No weights are read.
Usage: python -I gguf_tensor_table.py OUT.jsonl SLICE_DIR
"""
import json, os, struct, sys, time, urllib.request

# ggml type id -> (name, block elements, block bytes)
T = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
     7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
     12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2),
     16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
     20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136)}


class Short(Exception):
    pass


def parse(b):
    p = [0]

    def rd(fmt):
        n = struct.calcsize('<' + fmt)
        if p[0] + n > len(b):
            raise Short()
        v = struct.unpack_from('<' + fmt, b, p[0]); p[0] += n; return v[0]

    def rs():
        n = rd('Q')
        if p[0] + n > len(b):
            raise Short()
        s = b[p[0]:p[0] + n]; p[0] += n; return s.decode('utf-8', 'replace')
    sz = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

    def rv(t):
        if t == 8:
            return rs()
        if t == 9:
            et = rd('I'); n = rd('Q')
            if et == 8:
                for _ in range(n):
                    rs()
                return '[%d strings]' % n
            out = [rv(et) for _ in range(n)]
            return out if n < 8 else '[%d items]' % n
        return rd(sz[t])
    assert b[:4] == b'GGUF'
    p[0] = 4
    rd('I'); nt = rd('Q'); nkv = rd('Q'); kv = {}
    for _ in range(nkv):
        k = rs(); t = rd('I'); kv[k] = rv(t)
    ts = []
    for _ in range(nt):
        name = rs(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; t = rd('I'); rd('Q')
        ne = 1
        for d in dims:
            ne *= d
        tn, be, bb = T[t]
        ts.append((name, dims, tn, ne * bb // be))
    return kv, ts


def fetch(repo, fn, n, slicedir):
    path = os.path.join(slicedir, fn + '.%dMB' % (n >> 20))
    if os.path.exists(path):
        return open(path, 'rb').read()
    url = 'https://huggingface.co/%s/resolve/main/%s' % (repo, fn)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={'Range': 'bytes=0-%d' % (n - 1), 'User-Agent': 'gguf-header-check'})
            b = urllib.request.urlopen(req, timeout=120).read()
            break
        except Exception as e:
            print('retry', fn, e, file=sys.stderr); time.sleep(5)
    open(path, 'wb').write(b)
    return b


def table(get):
    n = 8 << 20
    while True:
        b = get(n)
        try:
            return parse(b)
        except Short:
            n *= 2


FILES = [  # (label, repo, filename, local path or None)
    ('pi 0.5B F16', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-fp16.gguf', None),
    ('pi 0.5B Q2_K', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q2_k.gguf', None),
    ('pi 0.5B Q3_K_M', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q3_k_m.gguf', None),
    ('pi 0.5B Q4_0', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q4_0.gguf', None),
    ('pi+laptop 0.5B Q4_K_M', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q4_k_m.gguf', 'C:/llmpc/models/hr.gguf'),
    ('pi 0.5B Q5_0', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q5_0.gguf', None),
    ('pi 0.5B Q5_K_M', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q5_k_m.gguf', None),
    ('pi 0.5B Q6_K', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q6_k.gguf', None),
    ('pi 0.5B Q8_0', 'Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q8_0.gguf', None),
    ('pi 1.5B Q2_K', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q2_k.gguf', None),
    ('pi 1.5B Q3_K_M', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q3_k_m.gguf', None),
    ('pi 1.5B Q4_0', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_0.gguf', None),
    ('pi+laptop 1.5B Q4_K_M', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf', None),
    ('pi 1.5B Q5_0', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q5_0.gguf', None),
    ('pi 1.5B Q5_K_M', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q5_k_m.gguf', None),
    ('pi 1.5B Q6_K', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q6_k.gguf', None),
    ('pi 1.2B Q4_0', 'bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q4_0.gguf', None),
    ('pi+laptop 1.2B Q4_K_M', 'bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q4_K_M.gguf', None),
    ('pi 1.2B Q5_K_M', 'bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q5_K_M.gguf', None),
    ('pi 1.2B Q6_K', 'bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q6_K.gguf', None),
    ('pi 1.2B Q8_0', 'bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q8_0.gguf', None),
    ('laptop 3.1B Q4_K_M', 'Qwen/Qwen2.5-3B-Instruct-GGUF', 'qwen2.5-3b-instruct-q4_k_m.gguf', None),
    ('laptop 7.6B Q4_K_M shard1', 'Qwen/Qwen2.5-7B-Instruct-GGUF', 'qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf',
     'C:/llmpc/models/rz7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf'),
    ('laptop 7.6B Q4_K_M shard2', 'Qwen/Qwen2.5-7B-Instruct-GGUF', 'qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf',
     'C:/llmpc/models/rz7b/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf'),
]

out, slicedir = sys.argv[1], sys.argv[2]
os.makedirs(slicedir, exist_ok=True)
with open(out, 'w') as fo:
    for label, repo, fn, local in FILES:
        if local and os.path.exists(local):
            get = lambda n, local=local: open(local, 'rb').read(n)
            src = 'local ' + local
        else:
            get = lambda n, repo=repo, fn=fn: fetch(repo, fn, n, slicedir)
            src = 'hf range ' + repo
        kv, ts = table(get)
        byname = {x[0]: x for x in ts}
        te = byname.get('token_embd.weight'); ow = byname.get('output.weight')
        rec = dict(label=label, file=fn, source=src, n_tensors=len(ts), tensor_bytes=sum(x[3] for x in ts),
                   token_embd=None if te is None else dict(dims=te[1], type=te[2], bytes=te[3]),
                   output=None if ow is None else dict(dims=ow[1], type=ow[2], bytes=ow[3]),
                   file_type=kv.get('general.file_type'), split_no=kv.get('split.no'),
                   split_count=kv.get('split.count'))
        fo.write(json.dumps(rec) + '\n'); fo.flush()
        print(label, rec['tensor_bytes'], rec['token_embd'], 'output' if ow else 'NO output.weight (tied)')
