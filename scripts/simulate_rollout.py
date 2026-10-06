import json
import re

# Simulate diverse model responses across turns to verify the dynamic mentor logic
class MockGemmaModel:
    def __init__(self, target_file, target_line, old_string, new_string):
        self.target_file = target_file
        self.target_line = target_line
        self.old_string = old_string
        self.new_string = new_string
        self.turn = 0

    def generate_response(self, last_obs):
        self.turn += 1
        if self.turn == 1:
            return f"I need to understand the problem in the repo.\n\ncode_analyzer(task=\"Investigate defect in repo\")"
        elif self.turn == 2:
            return f"I should check the repository files to see the directory layout.\n\nrun_command(command=\"ls -la\")"
        elif self.turn == 3:
            # Maybe it runs another search command
            return f"Let me search for files related to this module.\n\nrun_command(command=\"find . -name '*.py' | head -n 10\")"
        elif self.turn == 4:
            # Let's say it inspects the target file
            return f"Now I will read the file {self.target_file} around line {self.target_line}.\n\nread_file(filepath=\"{self.target_file}\", start_line={max(1, self.target_line-20)}, end_line={self.target_line+30})"
        elif self.turn == 5:
            # Write a reproducer
            return f"Let's write a reproducer script in /tmp/ to reproduce the issue.\n\nrun_command(command=\"python3 -c 'print(1)'\")"
        elif self.turn == 6:
            # It might repeat or run tests
            return f"I will now apply the edit to fix the defect.\n\nedit_file(filepath=\"{self.target_file}\", old_string=\"{self.target_file}\", new_string=\"{self.target_file}\")"
        elif self.turn == 7:
            return f"Let me run tests to verify.\n\nrun_command(command=\"python3 -c 'print(\\\"test passed\\\")'\")"
        else:
            return f"All checks passed. Calling submit_patch.\n\nsubmit_patch()"

print("Simulation mock model ready.")
