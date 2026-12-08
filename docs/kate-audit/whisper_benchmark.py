import gc, json, time
from faster_whisper import WhisperModel
wav='docs/kate-audit/blue-box.wav'
for device, precision in [('cpu', 'int8'), ('cuda', 'float16')]:
    model=WhisperModel('models/whisper/tiny',device=device,compute_type=precision)
    values=[]
    for _ in range(4):
        start=time.perf_counter()
        segments, info=model.transcribe(wav, beam_size=5, language='en')
        text=' '.join(s.text for s in segments).strip()
        values.append(time.perf_counter()-start)
    print(json.dumps({'device':device,'seconds':values,'text':text}),flush=True)
    del model
    gc.collect()
