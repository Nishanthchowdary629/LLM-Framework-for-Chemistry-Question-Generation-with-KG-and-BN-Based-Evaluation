import threading
import requests
import time
import random

URL = "http://127.0.0.1:5000"

def fake_user(user_id):
    for i in range(20):
        response = requests.get(URL)
        print(f"User {user_id} -> Request {i+1} -> Status {response.status_code}")
        time.sleep(random.uniform(0.2, 1))

threads = []

for i in range(50):
    t = threading.Thread(target=fake_user, args=(i+1,))
    threads.append(t)
    t.start()

for t in threads:
    t.join()

print("Traffic simulation completed.")