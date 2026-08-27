import requests

with open('dummy.txt', 'wb') as f:
    f.write(b'This is a text file with information about AI.')

with open('dummy.txt', 'rb') as f:
    files = {'files': ('dummy.txt', f, 'text/plain')}
    try:
        response = requests.post('http://localhost:8000/api/upload', files=files)
        print("Status code:", response.status_code)
        print("Response:", response.text)
    except Exception as e:
        print("Exception:", e)
