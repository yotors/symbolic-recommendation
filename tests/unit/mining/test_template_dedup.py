import subprocess
import sys
from pathlib import Path


def _check_template_parity():
    from petta import PeTTa
    runtime = PeTTa()
    miner = Path(__file__).resolve().parents[3] / 'miner'
    runtime.load_metta_file(str(miner / 'helpers.metta'))
    runtime.load_metta_file(str(miner / 'fpMiner.metta'))
    runtime.process_metta_string('''
      (= (previous-value-templates $db $min)
        (alpha-unique-atom
          (collapse (match $db ($functor $_left $value)
            (connected-value-template $db $functor $value exposure $min)))))
      (= (previous-schema-templates $db $schemas $min)
        (alpha-unique-atom
          (collapse
            (let ($functor $left-type $_right-type $mode) (superpose $schemas)
              (if (or (== $mode value) (== $mode both))
                  (match $db ($functor $_left $value)
                    (connected-value-template $db $functor $value $left-type $min))
                  (empty))))))
      !(bind! &template_parity (new-space))
    ''')
    for fact in ('(topic c1 "ai")', '(topic c2 "ai")', '(topic c3 "news")',
                 '(format c1 "article")', '(format c2 "article")', '(format c3 "video")',
                 '(engagement c1 "click")', '(engagement c2 "skip")', '(engagement c3 "click")'):
        runtime.process_metta_string(f'!(add-atom &template_parity {fact})')
    for minimum in (1, 2, 3):
        old = runtime.process_metta_string(f'!(previous-value-templates &template_parity {minimum})')
        new = runtime.process_metta_string(f'!(connected-default-value-templates &template_parity {minimum})')
        assert old == new
        schema = '((topic exposure label value) (format exposure label both))'
        old = runtime.process_metta_string(f'!(previous-schema-templates &template_parity {schema} {minimum})')
        new = runtime.process_metta_string(f'!(connected-schema-value-templates &template_parity {schema} {minimum})')
        assert old == new


def test_deduplicated_templates_match_previous_support_semantics():
    # PeTTa definitions are process-global; isolate this independent library
    # load so other miner integration tests do not inherit duplicate clauses.
    subprocess.run([sys.executable, __file__], check=True, capture_output=True, text=True)


if __name__ == '__main__':
    _check_template_parity()
