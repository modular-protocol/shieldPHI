import yaml


class SubstitutionConfigLoader:
    def __init__(self, config_path):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self):
        with open(self.config_path, "r") as f:
            raw = yaml.safe_load(f)
        # Optional: Validate keys & allowed strategies
        return raw

    def get_strategy(self, phi_type):
        return self.config.get(phi_type, self.config.get('DEFAULT'))

    def list_phi_types(self):
        return list(self.config.keys())
