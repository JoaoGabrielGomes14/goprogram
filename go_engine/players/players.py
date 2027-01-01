from go_engine.network.cnn import CNN
from go_engine.custom_objects.basic_position import BasicPosition
from go_engine.sgf_processing.position_to_planes_full import convert_to_planes
import torch
from go_engine.custom_objects.board import Board
PASS = 361
MY_EYES_PLANE = 2
LEGAL_MOVES_PLANE = 4


class PlayerNoSearch():
    def __init__(self,model:CNN,amount_moves_playable:int):
        self.amount_moves_playable = amount_moves_playable
        self.model = model
        self.model.eval()


    def inference(self,board:Board) -> int:
        position = board.give_position()
        planes = convert_to_planes(position=position)
        planes_tensor = torch.from_numpy(planes).to("cuda")

        with torch.no_grad():
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                policy_logits , value_logits = self.model(planes_tensor)

        scores = policy_logits[0].float()

        legal_points = planes_tensor[0][LEGAL_MOVES_PLANE].flatten()
        illegal = torch.zeros(362,dtype=torch.bool,device="cuda")
        illegal[0:361] = legal_points == 0
        scores[illegal] = float("-inf")

        my_eye_points = planes_tensor[0][MY_EYES_PLANE].flatten()
        own_eyes = torch.zeros(362,dtype=torch.bool,device="cuda")
        own_eyes[0:361] = my_eye_points == 1
        scores[own_eyes] = float("-inf")

        if torch.isinf(scores[0:PASS]).all():
            scores[PASS] = 0.0
        else:
            scores[PASS] = float("-inf")

        top_scores , top_moves = torch.topk(scores,self.amount_moves_playable)
        probabilities = torch.softmax(top_scores,dim=0)
        choice = int(torch.multinomial(probabilities,1).item())
        move = int(top_moves[choice].item())

        return move
