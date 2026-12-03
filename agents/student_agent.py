"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from helpers import state_key             # for TT
from helpers import LINES                 # all the winning lines, used in the eval func this is for P2 so for the placeholder for eval func and ordering
from constants import *
import constants                          # ALLOW_MOVES if True u can place a new piece from your reserve or lift one of your own pieces, (this happens in this setting), if False u can only place pieces from the reserve
import numpy as np
import time

# added variables we need
TIME_BUDGET = 1.7         # seconds we allow ourselves per move (the limit is 2.0 s, 0.3 s safety margin) i should ask TA if 1.8 is better than 1.5               
MAX_DEPTH = 20             # safety cap on iterative deepening
WIN_SCORE = 1000000000     # score of a won position (plus the depth left, so faster wins score higher)
INF = float("inf")

# TT transposition table = a dict that remembers positions we already searched during a move(not in between depth)

TT_EXACT = 0   # we explored everything and we know the max is exactly that
TT_LOWER = 1   # score is at least value (we pruned because value >= beta)
TT_UPPER = 2   # same logic as lower but for min


class SearchTimeout(Exception):
    """raised inside alpha_beta when the time budget runs out."""


# --------------------------------------------------------------------- helper func

# flattening everything into indices cell by cell instead of a tuple (row col)
def build_flat_lines():
    """turns every winning line from (row, col) pairs into flat cell numbers
       returns: a list of tuples, one tuple of cell numbers per winning line"""

    flat_lines = []

    for line in LINES[WIN_LENGTH]:
        flat_line = []

        for row, col in line:
            index = row * BOARD_SIZE + col
            flat_line.append(index)

        flat_lines.append(tuple(flat_line))

    return flat_lines

FLAT_LINES = build_flat_lines()


# does the same job as top view , top_pieces uses regular python lists instead 
# the indices of the lists(own, sz) are the board cell position and the value 
# is which player is on the cell for own and which size object is on the cell for sz

# accessing a flat python list using one index is cheaper than indexing a multidimensional numpy array
# instead of performing several numpy operations to find the largest visible piece you simply loop through the 16 cells 
def top_pieces(board):
    """finds the top piece on each of the 16 cells
        takes: board (numpy)
        returns: own, sz - two lists of 16, own[i] is who owns the top piece of cell i (EMPTY, 1, 2 or OBSTACLE),
        sz[i] is its size (-1 if the cell is empty)"""
    
    own = [EMPTY] * 16
    sz = [-1] * 16
    
    for i, stack in enumerate(board.reshape(16, 3).tolist()):
        if stack[SMALL] == OBSTACLE:          # the obstacle fills all 3 slots
            own[i] = OBSTACLE
        elif stack[LARGE] != EMPTY:           # check the biggest slot first, it is the one on top
            own[i] = stack[LARGE]
            sz[i] = LARGE
        elif stack[MEDIUM] != EMPTY:
            own[i] = stack[MEDIUM]
            sz[i] = MEDIUM
        elif stack[SMALL] != EMPTY:
            own[i] = stack[SMALL]
            sz[i] = SMALL
    return own, sz

# same job as check winner but uses our list method (own)
#  checks both players in  one  pass over the lines with plain loops 
def find_winner(own, last_mover, other):
    """checks if someone has a full line, with the uncovering rule
       takes: own - the owner list from top_pieces, last_mover - the player who just moved, other - the other player
       returns: the winner (if both have a line the other player wins), or 0 if nobody won"""

    mover_won = False
    for line in FLAT_LINES:
        first = own[line[0]]                       # whoever owns the first cell of the line
        if first != last_mover and first != other: # empty or obstacle: nobody can own this line
            continue
        for i in line:
            if own[i] != first:                    # a cell that isn't theirs, line not complete
                break
        else:                                      # loop finished with no break = all cells are theirs
            if first == other:
                return other                       # the other player wins first (uncovering rule)
            mover_won = True                       # keep looking the other player might also have a line
    return last_mover if mover_won else 0

 # pretends to play a move on the board because alpha beta needs to pretend to play moves without actually changing the real game
def apply_move(board, reserves, player, move):
    """plays a move directly on board and reserves (changes them in place)
        takes: board, reserves, player - who plays it, move - the Move to play"""
    
    if move.src is None:                                  # placement from the reserve
        reserves[player, move.size] -= 1
    else:                                                 # board move: lift it from src
        board[move.src[0], move.src[1], move.size] = EMPTY
    board[move.dest[0], move.dest[1], move.size] = player

# undo the move we pretended to make cuz we want the og board state 
def undo_move(board, reserves, player, move):
    """takes back a move made with apply_move so board and reserves are like before
        takes: the same board, reserves, player and move that were given to apply_move"""
    
    board[move.dest[0], move.dest[1], move.size] = EMPTY
    if move.src is None:
        reserves[player, move.size] += 1
    else:
        board[move.src[0], move.src[1], move.size] = player

# all of this is just faster move generation, it doesn't cost anything===============================
# since our agent uses flattened cells, instead of calculating the row and column every time we generate a move we can simply access them using this 
CELL_RC = []
for row in range(BOARD_SIZE):
    for col in range(BOARD_SIZE):
        CELL_RC.append((row, col))     

# returns a list of all legal moves the current player can make in the current board state
def gen_moves(own, sz, reserves, player):
    """makes the list of every legal move for player, faster than get_valid_moves
        takes: own, sz - the lists from top_pieces, reserves, player - who is moving
        returns: a list of Moves, placements first then board moves"""
    
    moves = []
    res = reserves[player].tolist()                # how many small/medium/large pieces player has left

    # placements: small first, then medium, then large (same order as get_valid_moves)
    for s in (SMALL, MEDIUM, LARGE):
        if res[s] < 1:                             # none of that size left in the reserve
            continue
        for i in range(16):
            if own[i] != OBSTACLE and sz[i] < s:   # not the obstacle and empty or topped by a smaller piece
                moves.append(Move._unchecked(None, CELL_RC[i], s))

    if not constants.ALLOW_MOVES:                  # rule says no moving pieces on the board
        return moves

    # each of player's top pieces to every other cell where it fits
    for i in range(16):
        if own[i] != player:
            continue
        s = sz[i]                                  # size of the piece we would lift
        for j in range(16):
            if j != i and own[j] != OBSTACLE and sz[j] < s:
                moves.append(Move._unchecked(CELL_RC[i], CELL_RC[j], s))
    return moves


# =====================================================================  evaluation function
LINE_WEIGHTS = (0, 1, 10, 100, 1000)   # value of a line holding 0..4 of one player's top pieces
# ^I like this might use this
#     if plyr_count: => if plyr_count != 0
#            score += LINE_WEIGHTS[plyr_count]
#        elif opp_count:
#            score -= LINE_WEIGHTS[opp_count]


#  my_turn = True if player moves next from this position (needed for ideas 1 and 2 below)
def evaluate(own, sz, reserves, player, opponent, my_turn=True): # we no longer call the board we call our lists
    """scores a position that isn't over yet, positive is good for player and negative is good for opponent
        takes: own, sz - the lists from top_pieces, reserves, player, opponent,
           my_turn - True if player moves next from this position
        returns: the score, always strictly between -WIN_SCORE and WIN_SCORE"""
    score = 0
    my_threats = 0      # number of lines where we are one piece from winning
    opp_threats = 0     # same for the opponent

    for line in FLAT_LINES: # we now iterate over winning lines represented by flat indices instead of coordinate tuple
        opp_count = 0
        plyr_count = 0
        opp_large = False
        plyr_large = False
        blocked = False

        for i in line: # since each cell is now represented by a single index we no longer need separate row and col variables
            if own[i] == OBSTACLE: # same change here
                blocked = True
                break

            if own[i] == player:
                plyr_count += 1
                if sz[i] == LARGE:
                    plyr_large = True
            elif own[i] == opponent:
                opp_count += 1
                if sz[i] == LARGE:
                    opp_large = True

        if blocked:
            continue

        if ((plyr_count == WIN_LENGTH - 1) and (opp_large == False)): # high win. Lea: I changed it to dynamic win length it might be useless but it's more intuitive
            score += 100000
            my_threats += 1                 # SMART: count our threats
        elif ((opp_count == WIN_LENGTH - 1) and (plyr_large == False)): # high risk
            score -= 100000
            opp_threats += 1                # SMART: count their threats

        if (opp_count == WIN_LENGTH - 2):
            score -= 3000   # was 1000, 3000 won more games in testing (41W vs 28W over 80 games vs the original agent)
        if (plyr_count == WIN_LENGTH - 2): # cancel out if equal
            score += 3000  # was 1000

        if WIN_LENGTH == 4: # this applies to 4 in a row games cuz in a 3 in a row game 1 piece is already the winlength -2 which is above but this might be useless better safe than sorry
            if (opp_count == 1):
                score -= 100
            if (plyr_count == 1): # cancel out if equal
                score += 100

        if ((plyr_large == True) and (opp_large == False)):
            score += 100 # i changed it from 10k to 100 cuz it was worth more than 2 piece in a line, the agent would have overwhelming incentive to deploy large pieces early even if its not strategically necessary 
        elif ((opp_large == True) and (plyr_large == False)):
            score -= 100

    plyr_large_res = int(reserves[player, LARGE])
    opp_large_res = int(reserves[opponent, LARGE])
    score += 25 * (plyr_large_res - opp_large_res)

    # added this 
    # idea 1: whoever moves next and has a threat (one piece from winning) just finishes it
    # so that's almost a win for them a threat of the side that just moved can still be blocked
    if my_turn and my_threats > 0:
        score += 500000
    elif not my_turn and opp_threats > 0:
        score -= 500000

    # idea 2: double threat.  if the side not moving next has 2+ threats
    # the mover can only block one of them with a single move
    elif not my_turn and my_threats >= 2:
        score += 300000
    elif my_turn and opp_threats >= 2:
        score -= 300000

    score = max(-(WIN_SCORE - 1), min(WIN_SCORE - 1, score)) # added this, it'll make the estimate strictly below winscore so a high guess is never mistaken for a force win

    return score


def order_moves(board, reserves, player, moves, own=None):
    """sorts moves so the most promising ones are searched first, which makes alpha beta prune more
       takes: board, reserves, player - who is moving, moves - the list of legal moves,
              own - the owner list from top_pieces if we already have it (None = compute it here)
       returns: a new list with the same moves, best looking first"""
    
    opponent = 3 - player
    if own is None:              # alpha_beta already computed own, so only scan the board if we didn't get it
        own, _ = top_pieces(board)   # only the owners are needed here

    # one pass over the lines to mark the important cells
    my_win_cells = set()     # empty/coverable cells that would complete MY line
    opp_win_cells = set()    # cells that would complete the opponent's line (so we should block there)
    for line in FLAT_LINES:
        mine = 0
        theirs = 0
        for i in line:
            if own[i] == player:
                mine += 1
            elif own[i] == opponent:
                theirs += 1
        if mine == WIN_LENGTH - 1:
            for i in line:
                if own[i] != player:
                    my_win_cells.add(i)
        if theirs == WIN_LENGTH - 1:
            for i in line:
                if own[i] != opponent:
                    opp_win_cells.add(i)

    # heuristic that assigns a priority score to a move based on how promising it looks
    # different from evaluate since this attributes scores to moves and evaluate does it for the entire board state
    def move_score(move):
        """gives one move a quick score: wins, blocks, covering a piece, piece size, placements before board moves"""

        dest = move.dest[0] * BOARD_SIZE + move.dest[1]   # same cell numbering as FLAT_LINES
        s = 0
        if dest in my_win_cells:
            s += 10000            # wins right now
        if dest in opp_win_cells:
            s += 5000             # blocks their win
        if own[dest] == opponent:
            s += 100              # covers an opponent piece (takes it out of all its lines)
        s += move.size * 10       # bigger pieces first (a large can't be covered)
        if move.src is not None:
            s -= 5                # placements before board moves (lifting a piece can uncover theirs)
        return s

    return sorted(moves, key=move_score, reverse=True) # sorting based on this score 





@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    """our agent: iterative deepening alpha beta with a transposition table, killer moves and move ordering"""
    
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()

        # attributes for the agent 
        self.name = "StudentAgent"
        self.me = 0
        self.opp = 0
        self.deadline = 0.0
        self.nodes = 0
        self.tt = {}  # I added a transposition table, trading space for speed(emptied at the start of every move)

        # A killer move is a move that caused alpha beta pruning previously at a particular level of the search tree
        # we store two killer moves per ply so that if one move is illegal or fails to prune in another position we can have another promising move to try , two is standard in most cases i researched
        self.killers = []
        for ply in range(MAX_DEPTH + 2):      # +2 so every ply the search can reach has a slot
            self.killers.append([None, None])
        self.root_limit = 0  # This variable will hold the depth limit of current iterative deepening round                                                                            

        # stats from the last move for benchmarking
        self.last_depth = 0               # deepest search depth that fully finished
        self.last_nodes = 0               # positions visited
        self.last_score = 0               # score of the chosen move


    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # replaced  the TODO iterative deepening alpha-beta, stopping well before 2 s.
        self.me = player
        self.opp = opponent
        self.deadline = start + TIME_BUDGET
     
        self.tt.clear() # empties TT (during actual game turns not between depths)
        # This resets killer moves at the beginning of every actual game turn
        self.killers = []
        for ply in range(MAX_DEPTH + 2):
            self.killers.append([None, None])
        return self.iterative_deepening(board, reserves, start)


      # TT saves the result of alpha beta search into the TT after finished exploring a node
    def tt_store(self, key, depth, value, alpha0, beta0, best_move):
        """saves a search result in the TT with a flag that says if it's exact, a lower bound or an upper bound
           takes: key - the position, depth - how deep we searched it, value - its score,
               alpha0, beta0 - the og alpha and beta, best_move - the best move we found there"""
        
        if value <= alpha0: # alpha0 is og alpha
            flag = TT_UPPER       
        elif value >= beta0:
            flag = TT_LOWER       
        else:
            flag = TT_EXACT       
        self.tt[key] = (depth, value, flag, best_move)

    # remembers a killer move
    def add_killer(self, depth, move):
        """saves move as a killer move for this ply (keeps the 2 most recent ones)
           takes: depth - the depth left at this node, move - the move that caused the prune"""
        
        ply = self.root_limit - depth  # calculate which ply are we in
        slot = self.killers[ply] # retrieve the 2 killer move slots
        if slot[0] != move: # condition just prevents us from storing the same move in both slots                     
            slot[1] = slot[0]                      
            slot[0] = move  # puts the killer move in the slot             
            # essentially discard older killer moves to prioritize the two most recently successful ones      

    # This function moves legal killer moves to the front of the move list right after the TT move to increase the chances of pruning early
    def put_killers_first(self, ordered, depth, tt_move):
        """moves this ply's killer moves to the front of ordered, right after the TT move (changes ordered in place)
           takes: ordered - the sorted move list, depth - the depth left at this node, tt_move - the move saved in the TT or None"""
        
        ply = self.root_limit - depth # which pair of killer moves to retrieve
        if tt_move is not None and ordered and ordered[0] == tt_move: # Check whether each killer move can be used
            pos = 1                                
        else:
            pos = 0
        for k in self.killers[ply]:
            if k is not None and k != tt_move and k in ordered:   
                ordered.remove(k)
                ordered.insert(pos, k)
                pos += 1

    

    # alpha beta (the actual DFS)
    def alpha_beta(self, board, reserves, depth, alpha, beta, maximizing):
        """minimax with alpha beta pruning, returns the score of the position
            takes: board, reserves - the position (changed and put back during the search),
                depth - how many more moves to look ahead, alpha, beta - the best scores max and min can already guarantee,
                maximizing - True if it's our turn
                raises SearchTimeout if the time budget runs out"""
        
        # 2 sec move limit 
        self.nodes += 1
        if time.perf_counter()> self.deadline:
            raise SearchTimeout

        # this is base case
        if maximizing: # maximizing  if true its max's turn as Min just played 
            just_moved = self.opp
        else:
            just_moved = self.me

        # changed the top view func to my helper func
        own, sz = top_pieces(board)
        winner = find_winner(own, just_moved, 3 - just_moved)   # same rule as check_winner  but we used our own cuz its faster
        if winner == self.me:
            return WIN_SCORE + depth                      # we won +depth cuz it makes you win faster
        if winner == self.opp:
            return -(WIN_SCORE + depth)                   # they won

        # if no one won have i reached my search limit
        if depth == 0: # if yes estimate how good the position is
            return evaluate(own, sz, reserves, self.me, self.opp, my_turn=maximizing) # added the myturn

        # TT  have we already searched this exact position?
        if maximizing:
            key = state_key(board, reserves, self.me) # TT we generate a key that's the current game state (python dic)
        else:
            key = state_key(board, reserves, self.opp)
        tt_move = None
        entry = self.tt.get(key)
        if entry is not None: # if we have this position in the TT
            e_depth, e_value, e_flag, e_move = entry
            tt_move = e_move                              
            if e_depth >= depth:  # if the depth is shallower than what we found before we can potentially skip search, (cant be deeper cuz these are results worth updating)                       
                if e_flag == TT_EXACT:
                    return e_value                       
                if e_flag == TT_LOWER and e_value >= beta: # if actual beta is <= the stored one we can prune immediately if not we cant so just proceed with normal alpha beta
                    return e_value                      
                if e_flag == TT_UPPER and e_value <= alpha: # same logic but reversed
                    return e_value                       


        alpha0 = alpha    # store og alpha                             
        beta0 = beta      # store og beta               
        best_move_here = None # we haven't explored anything yet                          

        #  max node our turn, we pick the highest score
        if maximizing:
            best_value= -INF

            moves = gen_moves(own, sz, reserves, self.me) # used the fast generation 
            if not moves:                                 # no legal move = we lose (referee rule)
                return -(WIN_SCORE + depth)

            ordered = order_moves(board, reserves, self.me, moves, own) # the ordering that person 2 needed to implement

            # was here previously as well, move the best move last time first
            if tt_move is not None and tt_move in ordered:
                ordered.remove(tt_move)
                ordered.insert(0, tt_move)
            self.put_killers_first(ordered, depth, tt_move)   # try this level's killer moves right after the TT move

            # actual alpha beta algorithm
            for move in ordered:
                apply_move(board, reserves, self.me, move)    # play the move
                value = self.alpha_beta(board, reserves, depth - 1, alpha, beta, False)
                undo_move(board, reserves, self.me, move)     # put the board back

                if value > best_value:
                    best_value = value
                    best_move_here = move                 # TT remember the move responsible for that highest score
                if best_value > alpha:
                    alpha = best_value

                if alpha >= beta:
                    self.add_killer(depth, move)          # remember this killer move
                    break                                 # prune: the opponent will never allow this

            self.tt_store(key, depth, best_value, alpha0, beta0, best_move_here)   # save the result
            return best_value

        #  mins move, mirrors MAX but its MIN
        else:
            best_value = INF

            moves = gen_moves(own, sz, reserves, self.opp)   # was get_valid_moves(board, reserves, self.opp)
            if not moves:                                
                return WIN_SCORE + depth

            ordered = order_moves(board, reserves, self.opp, moves, own)


            if tt_move is not None and tt_move in ordered:
                ordered.remove(tt_move)
                ordered.insert(0, tt_move)
            self.put_killers_first(ordered, depth, tt_move)

            for move in ordered:
                apply_move(board, reserves, self.opp, move)
                value = self.alpha_beta(board, reserves, depth - 1, alpha, beta, True)
                undo_move(board, reserves, self.opp, move)

                if value < best_value:
                    best_value = value
                    best_move_here = move               
                if best_value < beta:
                    beta = best_value

                if alpha >= beta:
                    self.add_killer(depth, move)         
                    break                                

            self.tt_store(key, depth, best_value, alpha0, beta0, best_move_here)   
            return best_value

  
    
    def alpha_beta_limited(self, board, reserves, moves, limit): # gives you best move and score so it applies alpha beta at each of its branches
        """searches every root move to depth limit and picks the best one
           takes: board, reserves, moves - our legal moves (best looking first), limit - the depth limit for this round
           returns: best_move, best_score"""
   
  
        board, reserves = copy_state(board, reserves)   # if we time out midway these half changed copies are just thrown away
        self.root_limit = limit                          # KILLER: remember the depth limit of this round, to know how far from the root a node is
        alpha = -INF
        beta = INF
        best_move = moves[0]
        best_score = -INF

        for move in moves:
            apply_move(board, reserves, self.me, move)       # play our move
            # opponent replies next
            # (alpha_beta itself checks if this move already won or lost the game)
            score = self.alpha_beta(board, reserves, limit - 1, alpha, beta, False)
            undo_move(board, reserves, self.me, move)        # put the board back

            if score > best_score:
                best_move = move
                best_score = score
            if best_score > alpha:
                alpha = best_score

        return best_move, best_score


    def iterative_deepening(self, board, reserves, start):
        """searches depth 1, 2, 3, ... until time runs out or a forced win/loss is found
           takes: board, reserves, start - the time step() started
           returns: the best move from the deepest round that finished in time"""
        # get every legal move we can make rn (first layer of the tree)
        # except here we only need it once for the root
        moves = get_valid_moves(board, reserves, self.me)

        # if we somehow have no legal moves
        if not moves:                  
            # just return any move so step() doesnt crash this should lowkey be dead code but it's like an extra precaution
            return random_move(board, reserves, self.me)


        best_move = moves[0]             
        best_score = -INF
        completed_limit = 0
        self.nodes = 0

        # everything in try can get cut off by SearchTimeout
        try:
     
            for limit in range(1, MAX_DEPTH + 1):

                ordered = order_moves(board, reserves, self.me, moves)

                # ordering so that the best move we searched at a previous depth comes first 
                new_order = []
                new_order.append(best_move)
                for m in ordered:
                    if m != best_move:
                        new_order.append(m)
                ordered = new_order

                # running the dfs(alpha beta pruning in this case) for iterative deepening 
                best_move, best_score = self.alpha_beta_limited(board, reserves, ordered, limit)

                completed_limit = limit   # only reached if this round finished in time

                if abs(best_score) >= WIN_SCORE:
                    break                 # found a forced win or loss going deeper won't change it

        # alpha_beta raised SearchTimeout cuz we ran out of time in the middle of a round
        except SearchTimeout:
            pass                          # keep the result of the last completed round

        # save stats about this move so we can benchmark them later
        # they dont change which move we play
        self.last_depth = completed_limit     # how deep we fully searched
        self.last_nodes = self.nodes          # how many positions we looked at
        self.last_score = best_score          # how good we think our chosen move is

       
        return best_move
