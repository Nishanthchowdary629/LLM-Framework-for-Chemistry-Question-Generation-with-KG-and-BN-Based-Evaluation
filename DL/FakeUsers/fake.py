import threading
import time
import random

def fake_user(user_id):
    for i in range(10):
        print(f"User {user_id} is sending request {i+1}")
        time.sleep(random.uniform(0.5, 2))

threads = []

number_of_users = 20

for i in range(number_of_users):
    t = threading.Thread(target=fake_user, args=(i+1,))
    threads.append(t)
    t.start()

for t in threads:
    t.join()

print("\nAll fake users finished sending requests.")