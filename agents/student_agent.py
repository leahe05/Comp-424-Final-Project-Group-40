"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from helpers import LINES                 # ADDED: every winning line, for the evaluation function
from constants import *
import numpy as np
import time

#added variables we need
TIME_BUDGET = 1.5          # seconds we allow ourselves per move (the limit is 2.0 s)
NEXT_DEPTH_CUTOFF = 0.4    # don't start a new depth after 40% of the budget is used:
                           # the next depth usually takes many times longer than the last one
MAX_DEPTH = 20             # safety cap on iterative deepening
WIN_SCORE = 1_000_000      # score of a won position (plus the depth left, so faster wins score higher)
INF = float("inf")


class SearchTimeout(Exception):
    """raised inside alpha_beta when the time budget runs out."""


# ===================================================================== ADDED: Person 2's part
LINE_WEIGHTS = (0, 1, 10, 100, 1000)   # value of a line holding 0..4 of one player's top pieces


def evaluate(board, reserves, player, opponent):
    """PLACEHOLDER evaluation (Person 2 replaces this).

    Returns a score from `player`'s point of view: positive means `player` is better.
    For now: every line still winnable by only one side scores LINE_WEIGHTS[count] for that
    side. Lines through the obstacle are skipped (nobody can complete them).
    """
    owners, _ = top_view(board)
    own = owners.tolist()
    score = 0
    for line in LINES[WIN_LENGTH]:
        mine = 0
        theirs = 0
        blocked = False
        for r, c in line:
            o = own[r][c]
            if o == OBSTACLE:
                blocked = True
                break
            if o == player:
                mine += 1
            elif o == opponent:
                theirs += 1
        if blocked or (mine and theirs):
            continue                      # dead line: nobody can use it right now
        if mine:
            score += LINE_WEIGHTS[mine]
        elif theirs:
            score -= LINE_WEIGHTS[theirs]
    return score


def order_moves(board, reserves, player, moves):
    """PLACEHOLDER move ordering (Person 2 replaces this).

    Return `moves` sorted best-first. Better ordering = more alpha-beta cutoffs = deeper search.
    """
    return moves


# ===================================================================== ADDED: make / undo a move
def apply_move(board, reserves, player, move):
    #pretends to play a move on the board Because alpha-beta needs to pretend to play moves without actually changing the real game
    if move.src is None:                                  # placement from the reserve
        reserves[player, move.size] -= 1
    else:                                                 # board move: lift it from src
        board[move.src[0], move.src[1], move.size] = EMPTY
    board[move.dest[0], move.dest[1], move.size] = player


def undo_move(board, reserves, player, move):
    #undo the move we pretended to make cuz we want the og board state 
    board[move.dest[0], move.dest[1], move.size] = EMPTY
    if move.src is None:
        reserves[player, move.size] += 1
    else:
        board[move.src[0], move.src[1], move.size] = player


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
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
        return self.iterative_deepening(board, reserves, start)

    # ================================================================= ADDED: alpha-beta (the actual DFS)
    def alpha_beta(self, board, reserves, depth, alpha, beta, maximizing):
        
        #2 sec move limit 
        self.nodes += 1
        if time.perf_counter() > self.deadline:
            raise SearchTimeout

        # this is base case
        if maximizing: # maximizing = true its MAAX's turn as Min just played 
            just_moved = self.opp
        else:
            just_moved = self.me
        winner = check_winner(board, just_moved)          # also handles the uncovering rule
        if winner == self.me:
            return WIN_SCORE + depth                      # we won +depth cuz its makes you win faster 
        if winner == self.opp:
            return -(WIN_SCORE + depth)                   # they won

        # if no one won have i reached my search limit 
        if depth == 0: #if yes estimate how good the positon is 
            return evaluate(board, reserves, self.me, self.opp)

        # ---- MAX node: our turn, we pick the HIGHEST score
        if maximizing:
            best_value = -INF

            moves = get_valid_moves(board, reserves, self.me) # generate children
            if not moves:                                 # no legal move = we lose (referee rule)
                return -(WIN_SCORE + depth)

            ordered = order_moves(board, reserves, self.me, moves) # the ordering that person 2 need to implement

            #actual alpha beta algorithm
            for move in ordered:
                apply_move(board, reserves, self.me, move)    # play the move
                value = self.alpha_beta(board, reserves, depth - 1, alpha, beta, False)
                undo_move(board, reserves, self.me, move)     # put the board back

                if value > best_value:
                    best_value = value
                if best_value > alpha:
                    alpha = best_value

                if alpha >= beta:
                    break                                 # prune: the opponent will never allow this

            return best_value

        #  MIN's move, mirrors MAX but its MIN
        else:
            best_value = INF

            moves = get_valid_moves(board, reserves, self.opp) # generate children of node
            if not moves:                                 # no legal move = they lose (referee rule)
                return WIN_SCORE + depth

            ordered = order_moves(board, reserves, self.opp, moves)

            for move in ordered:
                apply_move(board, reserves, self.opp, move)   # play the move
                value = self.alpha_beta(board, reserves, depth - 1, alpha, beta, True)
                undo_move(board, reserves, self.opp, move)    # put the board back

                if value < best_value:
                    best_value = value
                if best_value < beta:
                    beta = best_value

                if alpha >= beta:
                    break                                 # prune: we will never allow this

            return best_value

    # ================================================================= ADDED: depth-limited alpha-beta
    def alpha_beta_limited(self, board, reserves, moves, limit): # gives you best move and score so it applies alpha beta at each of its branches
   
  
        board, reserves = copy_state(board, reserves)   # if we time out midway, these half-changed copies are just thrown away
        alpha = -INF
        beta = INF
        best_move = moves[0]
        best_score = -INF

        for move in moves:
            apply_move(board, reserves, self.me, move)       # play our move
            # opponent replies next, with limit - 1 moves left to look ahead
            # (alpha_beta itself checks if this move already won or lost the game)
            score = self.alpha_beta(board, reserves, limit - 1, alpha, beta, False)
            undo_move(board, reserves, self.me, move)        # put the board back

            if score > best_score:
                best_move = move
                best_score = score
            if best_score > alpha:
                alpha = best_score

        return best_move, best_score

    # ================================================================= ADDED: iterative deepening
    def iterative_deepening(self, board, reserves, start):
        # Get every legal move WE can make right now (the first layer of the tree).
        # except here we only need it once, for the root.
        moves = get_valid_moves(board, reserves, self.me)

        # If we somehow have no legal move at all...
        if not moves:                  
            # ...just return any move so step() still returns something instead of crashing.
            return random_move(board, reserves, self.me)


        best_move = moves[0]             
        best_score = -INF
        completed_limit = 0
        self.nodes = 0

        # Everything inside "try" can be interrupted by SearchTimeout. alpha_beta raises it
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

                #runnign the dfs(alpha beta pruning in this case) for iterative deepening 
                best_move, best_score = self.alpha_beta_limited(board, reserves, ordered, limit)

                completed_limit = limit   #only reached if this round finished in time

                if abs(best_score) >= WIN_SCORE:
                    break                 # found a forced win or loss going deeper won't change it

    
                if time.perf_counter() - start > NEXT_DEPTH_CUTOFF * TIME_BUDGET:
                    break                 # not enough time left to finish another round

        # alpha_beta raised SearchTimeout because the clock ran out partway through a round.
        except SearchTimeout:
            pass                          # keep the result of the last completed round

        # Save stats about this move so Person 3 can print/benchmark them later.
        # They don't change which move we play.
        self.last_depth = completed_limit     # how deep we fully searched
        self.last_nodes = self.nodes          # how many positions we looked at
        self.last_score = best_score          # how good we think our chosen move is

        # The answer: the best move from the deepest round that finished in time.
        return best_move
