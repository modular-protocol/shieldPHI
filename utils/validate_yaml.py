import yaml
from cerberus import Validator

# Detection config schema
detection_schema = {
    'profiles': {
        'type': 'dict',
        'valuesrules': {
            'type': 'dict',
            'schema': {
                'description': {'type': 'string'},
                'adversarial_audit': {
                    'type': 'dict',
                    'schema': {
                        'enabled': {'type': 'boolean', 'required': True},
                        'risk_thresholds': {
                            'type': 'dict',
                            'schema': {
                                'qid': {'type': 'string', 'allowed': ['low', 'medium', 'high'], 'required': True},
                                'membership_inference': {'type': 'string', 'allowed': ['strict', 'moderate', 'lenient'], 'required': True},
                                'embedding_leakage': {'type': 'string', 'allowed': ['strict', 'moderate', 'lenient'], 'required': True},
                            },
                            'required': True
                        },
                        'fallback_action': {'type': 'string', 'allowed': ['reject', 'log_and_warn', 'none'], 'required': True}
                    },
                    'required': True
                },
                'detection_tuning': {
                    'type': 'dict',
                    'schema': {
                        'regex_confidence_threshold': {'type': 'float', 'min': 0, 'max': 1, 'required': True},
                        'dictionary_confidence_threshold': {'type': 'float', 'min': 0, 'max': 1, 'required': True},
                        'ner_confidence_threshold': {'type': 'float', 'min': 0, 'max': 1, 'required': True},
                    }
                },
                'substitution': {
                    'type': 'dict',
                    'schema': {
                        'mode': {'type': 'string', 'allowed': ['pseudonymize', 'minimal', 'mask']},
                        'ensure_consistency': {'type': 'boolean'},
                        'fallback_masking': {'type': 'boolean'}
                    }
                },
                'logging': {
                    'type': 'dict',
                    'schema': {
                        'level': {'type': 'string', 'allowed': ['error', 'info', 'debug']},
                        'track_borderline': {'type': 'boolean'}
                    }
                },
            },
        },
        'required': True
    },
    'general': {
        'type': 'dict',
        'schema': {
            'default_profile': {'type': 'string', 'required': True},
            'profiles_available': {'type': 'list', 'schema': {'type': 'string'}, 'required': True}
        }
    }
}

# Substitution config schema
substitution_schema = {
    'type': 'dict',
    'keysrules': {'type': 'string'},   # PHI keys (dynamic keys) must be strings
    'valuesrules': {
        'type': 'dict',
        'schema': {
            'strategy': {'type': 'string', 'allowed': ['dummy', 'mask', 'shift', 'hash'], 'required': True},
            'dataset': {'type': 'string', 'nullable': True, 'required': False},
            'consistency': {'type': 'boolean', 'default': False, 'required': False},
            'casing': {'type': 'string', 'allowed': ['preserve', 'lower', 'upper', 'title'], 'default': 'preserve', 'required': False},
            'range_days': {'type': 'integer', 'min': 0, 'required': False},
            'range_years': {'type': 'integer', 'min': 0, 'required': False},
            'mask_char': {'type': 'string', 'minlength': 1, 'default': '*', 'required': False},
            'hash_function': {'type': 'string', 'nullable': True, 'required': False},
            'salt': {'type': 'string', 'nullable': True, 'required': False},
            'preserve_temporal_order': {'type': 'boolean', 'required': False},
        }
    }
}


def validate_detection_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    v = Validator(detection_schema)
    if v.validate(config):
        print("Detection config is valid.")
    else:
        print("Detection config is invalid:")
        print(v.errors)


def validate_substitution_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    v = Validator(substitution_schema)
    if v.validate(config):
        print("Substitution config is valid.")
    else:
        print("Substitution config is invalid:")
        print(v.errors)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python validate_configs.py <detection_config.yaml> <substitution_config.yaml>")
        sys.exit(1)

    detection_config_path = sys.argv[1]
    substitution_config_path = sys.argv[2]

    validate_detection_config(detection_config_path)
    validate_substitution_config(substitution_config_path)
