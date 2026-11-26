##read sgf game records and turn them into plays
from goprogram import Board

"""(;
SZ[19]  size
WR[6d]  rank of white player
BR[9d]  rank of black player
KM[0.50]    komi
RE[B+Time]  result. B,W team, after method, this case by time, r is resignation, points is as espected
HA[5]  handicap, number of stones black gets, if exists white starts 
;AB[dd];AB[pd];AB[jj];AB[dp];AB[pp];W[nq];B[lq];W[qn];B[np];W[mp];B[mq];W[qp];B[qq];W[op];B[no];W[pq];B[po];W[oo];B[on];W[oq];B[pn];W[qo];B[qm];W[rm];B[pl];W[ql];B[pm];W[qr];B[rq];W[rr];B[rl];W[sn];B[qk];W[fq];B[hq];W[fo];B[dn];W[jq];B[ip];W[mo];B[nn];W[jp];B[nr];W[or];B[os];W[pr];B[jo];W[hr];B[gr];W[ko];B[ir];W[jr];B[io];W[kp];B[kn];W[ln];B[lm];W[lr];B[mn];W[dq];B[ep];W[cq];B[eq];W[bo];B[mr];W[kr];B[lo];W[lp];B[bn];W[co];B[cn];W[er];B[fr];W[ds];B[en];W[cf];B[ch];W[ef];B[fd];W[ei];B[cj];W[gf];B[fg];W[ff];B[dg];W[df];B[fh];W[gd];B[gc];W[hc];B[hd];W[ge];B[fb];W[gb];B[fc];W[ic];B[id];W[jc];B[jd];W[kc];B[kd];W[ld];B[le];W[md];B[bd];W[bh];B[bi];W[hh];B[if];W[jg];B[me];W[jf];B[ke];W[ji];B[gg];W[hg];B[hf];W[kj];B[nd];W[nc];B[oc];W[mb];B[nb];W[mc];B[fi];W[ij];B[jk];W[kk];B[ik];W[lh];B[hj];W[ne];B[nf];W[od];B[oe];W[nd];B[mg];W[pe];B[of];W[qd];B[pc];W[qe];B[qc];W[rc];B[rb];W[rd];B[na];W[ra];B[sb];W[qb];B[pb];W[pa];B[qa];W[ie];B[he];W[qb];B[ni];W[ob];B[mj];W[ii];B[ig];W[hk];B[hl];W[gk];B[gj];W[fk];B[fj];W[im];B[jl])
"""
"""(;
SZ[19]  
WR[6d]
BR[9d]
KM[0.50]
RE[B+Time]
HA[5]
;AB[dd];AB[pd];AB[jj];AB[dp];AB[pp];W[nq];B[lq];W[qn];B[np];W[mp];B[mq];W[qp];B[qq];W[op];B[no];W[pq];B[po];W[oo];B[on];W[oq];B[pn];W[qo];B[qm];W[rm];B[pl];W[ql];B[pm];W[qr];B[rq];W[rr];B[rl];W[sn];B[qk];W[fq];B[hq];W[fo];B[dn];W[jq];B[ip];W[mo];B[nn];W[jp];B[nr];W[or];B[os];W[pr];B[jo];W[hr];B[gr];W[ko];B[ir];W[jr];B[io];W[kp];B[kn];W[ln];B[lm];W[lr];B[mn];W[dq];B[ep];W[cq];B[eq];W[bo];B[mr];W[kr];B[lo];W[lp];B[bn];W[co];B[cn];W[er];B[fr];W[ds];B[en];W[cf];B[ch];W[ef];B[fd];W[ei];B[cj];W[gf];B[fg];W[ff];B[dg];W[df];B[fh];W[gd];B[gc];W[hc];B[hd];W[ge];B[fb];W[gb];B[fc];W[ic];B[id];W[jc];B[jd];W[kc];B[kd];W[ld];B[le];W[md];B[bd];W[bh];B[bi];W[hh];B[if];W[jg];B[me];W[jf];B[ke];W[ji];B[gg];W[hg];B[hf];W[kj];B[nd];W[nc];B[oc];W[mb];B[nb];W[mc];B[fi];W[ij];B[jk];W[kk];B[ik];W[lh];B[hj];W[ne];B[nf];W[od];B[oe];W[nd];B[mg];W[pe];B[of];W[qd];B[pc];W[qe];B[qc];W[rc];B[rb];W[rd];B[na];W[ra];B[sb];W[qb];B[pb];W[pa];B[qa];W[ie];B[he];W[qb];B[ni];W[ob];B[mj];W[ii];B[ig];W[hk];B[hl];W[gk];B[gj];W[fk];B[fj];W[im];B[jl])
"""

def return_inside_brackets(text:str)->str:
    inside_string = ""
    if text[0] == "[":
        for char in text[1:]:
            if char != "]":
                inside_string += char      
            else:
                return inside_string       
            

def parse_text(text:str):
    """parse the text and make a dict of the info on the game"""
    lines = []
    line = ""
    for char in text:
        if char != "\n":                   
            line += char                   
        else:
            lines.append(line)
            line = ""                      
    lines.append(line)

    settings = {"SZ":None, "WR":None, "BR":None, "KM":None, "RE":None, "HA":None}
    for line in lines:
        what_is = line[:2]                 
        if what_is in settings:
            settings[what_is] = return_inside_brackets(line[2:])   

    if settings["SZ"] is None:
        settings["SZ"] = "19"
    if settings["KM"] is None:
        settings["KM"] = "0"
    if settings["HA"] is None:
        settings["HA"] = "0"
    settings["SZ"] = int(settings["SZ"])
    settings["KM"] = float(settings["KM"])
    settings["HA"] = int(settings["HA"])

    for line in lines:
        if line[:1] == ";":                      
            settings["plays"] = parse_moves(line)
    
    return settings                        

#assume for now standart 19 size
def parse_moves(line:str)->list:
    """parse the moves played, returns (who, index) with who "AB", "B" or "W", index None for a pass"""
    if line[0] != ";":
        return
    plays = []
    letter_to_number = dict(zip("abcdefghijklmnopqrs", range(0, 19)))   # 5

    for move in line[1:].split(";"):  #split into moves
        who = ""
        for char in move:                        #build who , stop at entry
            if char == "[":
                break
            who += char
        value = return_inside_brackets(move[len(who):]) #remove one or two letters depending

        if value == "" or value == "tt":          #find pass
            plays.append((who, None))
        else:
            collumn = letter_to_number[value[0]]  
            row = letter_to_number[value[1]]
            plays.append((who, row*19 + collumn)) 
    return plays

def run_game(text:str):
    analize = parse_text(text)             
    size = analize["SZ"]
    komi = analize["KM"]

    board = Board(size=size,komi=komi)
    plays = analize["plays"]

    for player,move in plays:
        if player in ("AB","AW") and move is not None:   
            board.cells[move] = -1 if player == "AB" else 1
            board.available_plays.remove(move)
    board.history = {board.cells.tobytes()}

    for player,move in plays:
        if player in ("AB","AW"):           
            continue
        if player == "B":
            board.turn = -1
        elif player == "W":
            board.turn = 1
        if move is None:
            board.pass_turn()
        else:
            board.play_turn(move)
                                         
    print(board.cells)
    print(board.score())

