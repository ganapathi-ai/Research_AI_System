import requests

with open('dummy.pdf', 'wb') as f:
    f.write(b'%PDF-1.4 dummy file')

with open('dummy.pdf', 'rb') as f:
    files = {'files': ('dummy.pdf', f, 'application/pdf')}
    try:
        response = requests.post('http://localhost:8000/api/upload', files=files)
        print("Status code:", response.status_code)
        print("Response:", response.text)
    except Exception as e:
        print("Exception:", e)
