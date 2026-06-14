from datetime import datetime

result = "PNEUMONIA"
confidence = 0.96

with open(
    "outputs/prediction_log.txt",
    "a"
) as f:

    f.write(
        f"{datetime.now()} | {result} | {confidence}\n"
    )