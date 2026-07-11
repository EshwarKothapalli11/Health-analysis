import sys

def fix_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    imports_to_move = []
    other_lines = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('from training.utils.optuna_utils import'):
            imports_to_move.append(line.rstrip() + "  # noqa: E402\n")
            i += 1
            while i < len(lines) and ')' not in lines[i - 1]:
                imports_to_move.append(lines[i].rstrip() + "  # noqa: E402\n")
                i += 1
            continue
        elif line.startswith('import config'):
            imports_to_move.append("import config  # noqa: E402\n")
        elif line.startswith('sys.path.insert'):
            i += 1
            while i < len(lines) and ')))' not in lines[i - 1]:
                i += 1
            continue
        else:
            other_lines.append(line)
        i += 1
            
    out = []
    inserted = False
    for line in other_lines:
        if line.startswith('import numpy') and not inserted:
            out.append("sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # noqa: E402\n")
            out.extend(imports_to_move)
            out.append(line)
            inserted = True
        else:
            out.append(line)
            
    with open(filepath, 'w', encoding='utf-8') as f:
        f.writelines(out)

fix_file('training/models/diabetes_model.py')
fix_file('training/models/heart_model.py')
