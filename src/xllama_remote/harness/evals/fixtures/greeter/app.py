"""Print a greeting for every user in users.json."""

import json
from pathlib import Path


def greeting(user):
    return f"Hello, {user['first']} {user['last_name']}!"


def main():
    users = json.loads(Path(__file__).with_name("users.json").read_text())
    for user in users:
        print(greeting(user))


if __name__ == "__main__":
    main()
