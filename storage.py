def log_question(message: str) -> None:
    with open("events.log", "a") as f:
        f.write(f"{message}\n")
def log_requests(message: str):
    with open("requests.log", "a") as f:
        f.write(f"{message}\n")