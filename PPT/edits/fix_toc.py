import sys, io

path = sys.argv[1]
lines = io.open(path, encoding='utf-8').read().split('\n')

def find(id_):
    tag = 'id="%s"' % id_
    for i, l in enumerate(lines):
        if tag in l:
            return i
    return -1

def drop(id_):
    i = find(id_)
    if i < 0:
        return
    if '<Box' in lines[i]:
        j = i + 1
        while j < len(lines) and lines[j].strip() != '</Box>':
            j += 1
        del lines[i:j + 1]
    else:
        del lines[i]

def move(id_, old, new, span=8):
    if old == new:
        return
    i = find(id_)
    if i < 0:
        print('miss id', id_)
        return
    for k in range(i, min(i + span, len(lines))):
        pat = 'top: %d,' % old
        if pat in lines[k]:
            lines[k] = lines[k].replace(pat, 'top: %d,' % new, 1)
            return
    print('miss top', id_, old)

for eid in ['000122', '000120', '000121', '000129', '00012e']:
    drop(eid)

moves = [
    ('00011f', 218, 218), ('00011c', 301, 329), ('000119', 384, 440), ('000116', 467, 551),
    ('000125', 218, 218), ('000126', 301, 329), ('000127', 384, 440), ('000128', 467, 551),
    ('00012a', 0, 0), ('00012b', 83, 111), ('00012c', 166, 222), ('00012d', 249, 333),
    ('000130', 235, 235), ('000131', 317, 346), ('000132', 401, 457), ('000133', 485, 568),
    ('000135', 227, 227), ('000136', 309, 338), ('000137', 394, 449), ('000138', 477, 560),
]
for eid, old, new in moves:
    move(eid, old, new)

io.open(path, 'w', encoding='utf-8', newline='\n').write('\n'.join(lines))
print('ok')
