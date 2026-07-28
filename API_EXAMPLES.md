# REST API examples

Start:

```powershell
uvicorn license_plate_detection.api:app --host 0.0.0.0 --port 8000
```

## cURL on Windows

```powershell
curl.exe -X POST "http://localhost:8000/recognize" `
  -F "image=@samples/car.jpg"
```

Return the annotated JPEG as Base64 too:

```powershell
curl.exe -X POST `
  "http://localhost:8000/recognize?include_annotated_image=true" `
  -F "image=@samples/car.jpg" `
  -o response.json
```

## Python

```python
import base64
from pathlib import Path

import requests

with Path("samples/car.jpg").open("rb") as image:
    response = requests.post(
        "http://localhost:8000/recognize",
        files={"image": ("car.jpg", image, "image/jpeg")},
        params={"include_annotated_image": True},
        timeout=120,
    )

response.raise_for_status()
payload = response.json()
print(payload["plates"])

if encoded := payload.get("annotated_image_base64"):
    Path("outputs/api_result.jpg").write_bytes(base64.b64decode(encoded))
```

## JavaScript

```javascript
const form = new FormData();
form.append("image", fileInput.files[0]);

const response = await fetch(
  "http://localhost:8000/recognize?include_annotated_image=false",
  {
    method: "POST",
    body: form,
  },
);

if (!response.ok) {
  throw new Error(await response.text());
}

const result = await response.json();
console.log(result.plates);
```

The API accepts JPEG, PNG, WEBP and BMP up to 15 MB. Uploaded bytes are processed
in memory and are not persisted by the API.

