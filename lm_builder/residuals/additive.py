class AdditiveResidual:
    """
    Standard residual: every sublayer reads the running sum and adds its output
    back into it.
    """

    def __init__(self, embedding, _config):
        self.state = embedding

    @staticmethod
    def build_query(_embedding_dimension):
        return None

    def read(self, _query):
        return self.state

    def add(self, out):
        self.state = self.state + out

    def close_group(self):
        pass
