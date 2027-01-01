from go_engine.network.cnn import CNN
import torch

def load_state(location,model=CNN()):
    network = model
    network .load_state_dict(torch.load(location,map_location="cuda"))
    network = network.to("cuda")
    network.eval()
    return network


