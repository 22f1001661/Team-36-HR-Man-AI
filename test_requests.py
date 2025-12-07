import requests

base='http://localhost:8001'

job_payload={"job_id":"6","title":"Test 6","description":"desc","skills":[]}
print('Posting job...')
print(requests.post(f'{base}/jobs', json=job_payload).text)

app_payload={"application_id":"app-xyz","candidate_id":"candidate-xyz","name":"Candidate XYZ","summary":"Short summary","skills":[],"experience":[],"culture_tags":[],"years_experience":3,"notice_period_days":30}
print('Posting app...')
print(requests.post(f'{base}/jobs/6/applications', json=app_payload).status_code)
print(requests.post(f'{base}/jobs/6/applications', json=app_payload).text)
