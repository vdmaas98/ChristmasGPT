from music21 import converter,stream,note
import re
for i in range(8):
 abc=re.sub(r'(?m)^L1/', 'L:1/',open(f'{i}.abc').read())
 abc=re.sub(r'(?m)^M:3/4=\d+','M:3/4',abc)
 try:
  s=converter.parse(abc,format='abc')
  print(i,len(s.flatten().notes),[float(m.duration.quarterLength) for m in s.recurse().getElementsByClass(stream.Measure)])
 except Exception as e: print(i,type(e))
