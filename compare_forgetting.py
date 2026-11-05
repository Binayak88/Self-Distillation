
import json
import glob
import os

def load_results(base_dir):
    """Load results JSON - handles hidden directories."""
    # Search recursively including hidden directories
    files = []
    for root, dirs, filenames in os.walk(base_dir):
        for fn in filenames:
            if fn.startswith('results_') and fn.endswith('.json'):
                files.append(os.path.join(root, fn))
    if not files:
        return None
    with open(files[0], 'r') as f:
        return json.load(f)

def extract_metrics(data):
    if not data or 'results' not in data:
        return {}
    r = data['results']
    return {
        'hellaswag': r.get('hellaswag', {}).get('acc_norm,none', 'N/A'),
        'humaneval': r.get('humaneval', {}).get('pass@1,create_test', 'N/A'),
        'ifeval_prompt': r.get('ifeval', {}).get('prompt_level_strict_acc,none', 'N/A'),
        'mmlu': r.get('mmlu', {}).get('acc,none', 'N/A'),
        'truthfulqa_mc2': r.get('truthfulqa_mc2', {}).get('acc,none', 'N/A'),
        'winogrande': r.get('winogrande', {}).get('acc,none', 'N/A'),
    }

baseline = extract_metrics(load_results('./eval_outputs/forgetting_baseline'))
tooluse = extract_metrics(load_results('./eval_outputs/forgetting_tooluse'))
science = extract_metrics(load_results('./eval_outputs/forgetting_science'))

print("\n" + "="*95)
print("CATASTROPHIC FORGETTING COMPARISON")
print("="*95)
print(f"{'Benchmark':<18}{'Baseline':<13}{'Tooluse':<13}{'Science':<13}{'Tool Δ':<13}{'Sci Δ':<13}")
print("-"*95)

for metric in baseline.keys():
    b = baseline.get(metric, 'N/A')
    t = tooluse.get(metric, 'N/A')
    s = science.get(metric, 'N/A')

    t_diff = f"{(t-b)*100:+.2f}%" if isinstance(b,float) and isinstance(t,float) else "N/A"
    s_diff = f"{(s-b)*100:+.2f}%" if isinstance(b,float) and isinstance(s,float) else "N/A"

    b_str = f"{b*100:.2f}%" if isinstance(b,float) else str(b)
    t_str = f"{t*100:.2f}%" if isinstance(t,float) else str(t)
    s_str = f"{s*100:.2f}%" if isinstance(s,float) else str(s)

    print(f"{metric:<18}{b_str:<13}{t_str:<13}{s_str:<13}{t_diff:<13}{s_diff:<13}")

print("-"*95)
print("\nNote: Negative Δ = forgetting (performance drop) | Positive Δ = improvement")
print("="*95 + "\n")
