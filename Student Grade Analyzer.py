FILE = "Record.txt"
PASSING_AVERAGE = 75  # adjust to your instructor's passing mark


# ---------- Functions ----------
def load_records():
    records = []
    try:
        with open(FILE, "r") as file:
            for line in file:
                parts = line.strip().rsplit(" ", 3)  # allows names with spaces
                if len(parts) == 4:
                    try:
                        scores = list(map(int, parts[1:4]))
                    except ValueError:
                        continue
                    records.append({"name": parts[0], "scores": scores})
    except FileNotFoundError:
        pass
    return records


def save_records(records):
    with open(FILE, "w") as file:
        for A in records:
            file.write(f"{A['name']} {A['scores'][0]} {A['scores'][1]} {A['scores'][2]}\n")


def read_scores():
    """Ask for 3 quiz scores. Returns a list of ints, or None if invalid."""
    raw = input("Enter 3 quiz Scores: ").split()
    if len(raw) != 3:
        print("Input Invalid or not 3 quiz scores")
        return None
    try:
        scores = list(map(int, raw))
    except ValueError:
        print("Wrong input please Enter 3 scores or numbers")
        return None
    if any(s < 0 or s > 100 for s in scores):
        print("Scores must be from 0 to 100")
        return None
    return scores


def calculate_total(scores):
    return sum(scores)


def calculate_average(scores):
    return sum(scores) / len(scores)


def get_grade(average):
    if average >= 90:
        return "A"
    elif average >= 80:
        return "B"
    elif average >= 70:
        return "C"
    elif average >= 60:
        return "D"
    else:
        return "F"


def get_status(average):
    return "Passed" if average >= PASSING_AVERAGE else "Failed"


def find_record(records, name):
    for A in records:
        if A["name"].lower() == name.lower():
            return A
    return None


def display_record(A):
    total = calculate_total(A["scores"])
    average = calculate_average(A["scores"])
    print(f"Name: {A['name']}")
    print(f"Scores: {A['scores']}")
    print(f"Total: {total}")
    print(f"Average: {average:.2f}")
    print(f"Grade: {get_grade(average)}")
    print(f"Status: {get_status(average)}")


def display_report(records):
    if not records:
        print("No records yet.")
        return
    print(f"\n{'Name':<15}{'Scores':<16}{'Total':<8}{'Average':<9}{'Grade':<7}Status")
    print("-" * 62)
    averages = []
    for A in records:
        total = calculate_total(A["scores"])
        average = calculate_average(A["scores"])
        averages.append(average)
        print(f"{A['name']:<15}{str(A['scores']):<16}{total:<8}{average:<9.2f}"
              f"{get_grade(average):<7}{get_status(average)}")
    print("-" * 62)
    print(f"Class average: {sum(averages) / len(averages):.2f}")
    print(f"Highest average: {max(averages):.2f}")
    print(f"Lowest average: {min(averages):.2f}")
    passed = sum(1 for a in averages if a >= PASSING_AVERAGE)
    print(f"Passed: {passed}  Failed: {len(averages) - passed}\n")


# ---------- Main program ----------
def main():
    print("This is a Student Record System choose below\n")
    records = load_records()

    while True:
        choice = input("Add, Search, Delete, Modify, Check, Exit\n").lower()

        if choice == "add":
            name = input("Enter Name: ")
            scores = read_scores()
            if scores is None:
                continue
            records.append({"name": name, "scores": scores})
            save_records(records)

        elif choice == "search":
            A = find_record(records, input("Enter Name: "))
            if A:
                display_record(A)
            else:
                print("Not Found")

        elif choice == "delete":
            A = find_record(records, input("Enter Name: "))
            if A:
                records.remove(A)
                save_records(records)
                print("Deleted")
            else:
                print("Not Found")

        elif choice == "modify":
            A = find_record(records, input("Enter Name: "))
            if not A:
                print("Not Found")
                continue
            new_name = input("Enter New Name: ")
            scores = read_scores()
            if scores is None:
                print("Nothing changed")
                continue
            A["name"] = new_name
            A["scores"] = scores
            save_records(records)

        elif choice == "check":
            display_report(records)

        elif choice == "exit":
            break

        else:
            print("Enter Valid Choice")


main()