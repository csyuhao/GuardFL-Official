

class FederatedLearningTrainer:
    def __init__(self, *args, **kwargs):
        self.hyper_params = None

    def run(self, wandb_ins, *args, **kwargs):
        raise NotImplementedError()
