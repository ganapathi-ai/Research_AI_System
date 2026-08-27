import requests
from reportlab.pdfgen import canvas
from io import BytesIO

# Generate a minimal valid PDF
buffer = BytesIO()
c = canvas.Canvas(buffer)
c.drawString(100, 750, "Hello World")
c.save()
buffer.seek(0)

# Upload it
files = {'files': ('hello.pdf', buffer, 'application/pdf')}
try:
    response = requests.post('http://localhost:8000/api/upload', files=files)
    print("Status code:", response.status_code)
    print("Response:", response.text)
except Exception as e:
    print("Exception:", e)
