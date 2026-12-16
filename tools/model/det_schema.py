"""Developer-only shape contract. The end user supplies the original files."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
folder=root/'models/OpenOCRv2/det'
with (folder/'model.safetensors').open("rb") as f:
    data=json.loads(f.read(int.from_bytes(f.read(8),'little')))
data.pop('__metadata__',None)
schema=dict(config=json.loads((folder/'config.json').read_bytes()),
            weights={k:[v["dtype"],v["shape"]] for k,v in data.items()})
s=json.dumps(schema,separators=(',',':'))
(root/'src/native/det/det_schema.inc').write_text('static constexpr char det_schema[]=\n'+'\n'.join('R"SC('+s[i:i+4000]+')SC"' for i in range(0,len(s),4000))+';\n')
