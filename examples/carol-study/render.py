from music21 import converter,note
import numpy as np
from scipy.io import wavfile
abc=open('2.abc').read().replace('L1/8','T:Snowfall on the Canal\nL:1/8').replace(':||',':|')
open('snowfall.abc','w').write(abc)
s=converter.parse(abc,format='abc')
assert s.highestTime==48
s.write('midi',fp='snowfall.mid')
sr=24000
out=np.zeros(sr*33)
def strike(beat,midi,amp,length,bright=False):
 start=round(beat*.60*sr)
 y=out[start:start+int(sr*length)]
 t=np.arange(len(y))/sr
 a=2*np.pi*440*2**((midi-69)/12)*t
 if bright:
  wave=np.sin(a)+.32*np.sin(2.003*a)*np.exp(-5*t)+.18*np.sin(3.99*a)*np.exp(-8*t)+.05*np.sin(5.43*a)*np.exp(-12*t)
 else: wave=np.sin(a)+.24*np.sin(2*a)+.11*np.sin(3*a)
 y+=amp*wave*(1-np.exp(-t*(260 if bright else 40)))*np.exp(-4*t/length)*np.minimum(1,(length-t)*45)
for n in s.flatten().getElementsByClass(note.Note):
 strike(float(n.offset),n.pitch.midi,.7 if n.offset%3==0 else .54,1.25+.4*float(n.duration.quarterLength),True)
chords={'G':[43,55,59,62],'D':[38,54,57,62],'C':[36,55,60,64],'Em':[40,55,59,64],'Am':[45,52,57,60]}
for i,c in enumerate('G Em C D G G D G Em D G C Am G D G'.split()):
 bass,*triad=chords[c]
 strike(i*3,bass,.33,2)
 for j,p in enumerate(triad):
  strike(i*3+.5+j*.5,p,.17,1.55)
strike(48,55,.24,2.4)
strike(48,67,.4,2.9,True)
for shift,gain in [(1951,.13),(3549,.09),(5400,.05)]:out[shift:]+=out[:-shift]*gain
wavfile.write('snowfall.wav',sr,(out/abs(out).max()*30000).astype('int16'))
print(len(s.flatten().notes))
