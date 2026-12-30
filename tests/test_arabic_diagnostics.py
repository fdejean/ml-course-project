import sys
from pathlib import Path
sys.path.insert(0,str(Path('runs/aiaas-deepseek').resolve()))
from diagnose_arabic_failures import category

def test_diagnostic_redaction():
    assert category('parse: secret-provider-body')=='invalid_json_or_structure'
    assert category('429: secret-provider-body')=='http_429'
    assert category('unknown-secret')=='other_suppressed'
    assert category('teacher_refusal')=='teacher_refusal'

    assert category('parse: Unknown constitution article: 9.9')=='invalid_constitution_citation'
