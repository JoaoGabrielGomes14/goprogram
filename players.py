#make the players
from cnn import CNN
from basic_position import BasicPosition
from make_feature_planes import make_feature_planes
from featured_position import FeaturedPosition
import torch
from position_to_planes_full import convert_to_planes
import numpy as np

class PlayerNoSearch():
    def __init__(self,model:CNN, amount_moves_playable:int):
        self.amount_moves_playable = amount_moves_playable

        self.model = model
        self.model.eval()


    def inference(self,position:BasicPosition)->int:
        planes = convert_to_planes(position=position)
        planes_tensor = torch.from_numpy(planes).to("cuda")

        with torch.no_grad():
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                policy_logits , value_logits = self.model(planes_tensor)

        
        scores = policy_logits[0].float()
        
        legal_points = planes_tensor[0][4].flatten()

        illegal = torch.zeros(362,dtype=torch.bool,device="cuda")
        
        illegal[0:361] = legal_points == 0
        scores[illegal] = float("-inf") #make it never go to an illegfal

        top_scores , top_moves = torch.topk(scores, self.amount_moves_playable)

        probabilities = torch.softmax(top_scores , dim=0)

        choice = int(torch.multinomial(probabilities,1).item())
        move = int(top_moves[choice].item())

        return move


