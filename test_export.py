import requests

payload = {
    'markdown_content': '# Research Report\nThis is a test.\n## Findings\n- Item 1\n- Item 2\n**Bold Text**\n'
}
try:
    response = requests.post('http://localhost:8000/api/export/docx', json=payload)
    print("Status code:", response.status_code)
    if response.status_code == 200:
        with open('test_report.docx', 'wb') as f:
            f.write(response.content)
        print("Successfully saved test_report.docx")
    else:
        print("Response:", response.text)
except Exception as e:
    print("Exception:", e)
