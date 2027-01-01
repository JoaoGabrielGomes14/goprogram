
from go_engine.custom_objects.board import Board
from go_engine.network.cnn import CNN
from go_engine.sgf_processing.position_to_planes_full import convert_to_planes
import torch
import math



PASS = 361
MY_EYES_PLANE = 2
LEGAL_MOVES_PLANE = 4



class Node():
    def __init__(self,prior:float):
        self.prior = prior   #the porbaality the policy head gave tot his move, this comes from the mother node of this
        self.visit_count = 0 #samount of times the simulation has went through here
        self.total_value = 0.0  #added value of every possible explore bellow and this one,
        self.children = {} #dict of possible move : nodes

    def find_total_value(self):  #W = Q/N diide amount of value by the number of visits
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count


    def has_been_explored(self): #see if hjas children
        if len(self.children) > 0:
            return True
        return False


class PlayerWithSearch():
    def __init__(self,model:CNN,amount_moves_playable:int,amount_of_simulation:int,exploration_constant:float):  #amount of sims , amount of times we go to the rooot, the otehr thing, how mych i wan
        self.model = model                                                                                      # it to exploore more differentce isntead of going deeperj
        self.model.eval()
        self.amount_moves_playable = amount_moves_playable
        self.amount_of_simulation = amount_of_simulation
        self.exploration_constant = exploration_constant

    def inference(self,board:Board):  #same method as the no search player so i can later either make them inheriet or part of an abract class
        root = Node(1.0)
        priors , root_value = self.evaluate(board)
        self.expand(root,priors)

        for simulation_number in range(self.amount_of_simulation):
            node = root
            search_board = board.copy()
            search_path = [root]

            while node.has_been_explored():
                move , node = self.select_child(node)
                search_board.play_move(move)
                search_path.append(node)

            if search_board.is_game_over():
                leaf_value = self.game_result_value(search_board)
            else:
                priors , leaf_value = self.evaluate(search_board)
                self.expand(node,priors)

            self.backup(search_path,leaf_value)

        return self.most_visited_move(root) 

    def evaluate(self,board:Board): #like the no search one, just the the policy logits and the value, without argmax to get all the options
        position = board.give_position()
        planes = convert_to_planes(position=position)
        planes_tensor = torch.from_numpy(planes).to("cuda")

        with torch.no_grad():
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                policy_logits , value_logit = self.model(planes_tensor)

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

        probabilities = torch.softmax(scores,dim=0).cpu().numpy()
        priors = {}
        for move in range(362):
            if probabilities[move] > 0:
                priors[move] = float(probabilities[move])

        win_chance = torch.sigmoid(value_logit[0][0].float()).item()
        value = 2 * win_chance - 1
        return priors , value


    def expand(self,node:Node,priors:dict):
        for move in priors:
            node.children[move] = Node(priors[move])


    def select_child(self,node:Node):
        best_score = float("-inf")
        best_move = -1
        for move in node.children:
            child = node.children[move]
            exploration = self.exploration_constant * child.prior * math.sqrt(node.visit_count + 1) / (1 + child.visit_count)
            score = child.find_total_value() + exploration
            if score > best_score:
                best_score = score
                best_move = move
        return best_move , node.children[best_move]


    def game_result_value(self,board:Board) -> float:
        black_points , white_points = board.count_score()
        if black_points > white_points:
            winner = -1
        else:
            winner = 1
        if winner == board.turn:
            return 1.0
        return -1.0


    def backup(self,search_path:list,leaf_value:float):
        value_for_node = -leaf_value
        for path_index in range(len(search_path) - 1,-1,-1):
            node = search_path[path_index]
            node.visit_count += 1
            node.total_value += value_for_node
            value_for_node = -value_for_node


    def most_visited_move(self,root:Node) -> int:
        best_move = -1
        most_visits = -1
        for move in root.children:
            if root.children[move].visit_count > most_visits:
                most_visits = root.children[move].visit_count
                best_move = move
        return best_move
