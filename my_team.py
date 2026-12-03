# Our team for the pacman capture the flag contest.
#
# how each of our 2 agents picks a move every turn:
# features: we turn the game state into numbers the network understands:
#    - 10 probability distributions over the entire board: walls, our half, food we defend, food we can eat, capsules we defend,
#      capsules we can eat, this agent, the teammate, and where enemy A and enemy B probably are
#    - 22 numbers about the whole game: score, time left, food carried by each of the 4 agents, scared
#      time of each of the 4 agents, if this agent is our first or second agent, if each of the 4 agents
#      is a pacman, if we can see enemy A and enemy B, food left to eat, food left to defend, our distance
#      to our half and the distance to our teammate
#    - 17 numbers for each of the 5 moves: if its stop, distance to the closest food and if the move gets
#      closer or further, same for the closest capsule, same for our half, how deep inside a dead end we
#      end up, if we eat food, if we eat a capsule, if we end on our half, distance to the closest threat,
#      if we walk into a trap, if we end next to a threat, if we eat an enemy, chance an enemy is where
#      we land, and distance to our teammate
#    where an enemy we cant see is comes from a probability map that we update every turn 
#    the opponent tracker, this part is written by hand, its not learned)
# network: a convolutional neural network (resnet), trained before the contest, first
#    copying the best teams from the replays (Top 5 as when we tried with mroe it regressed), and then with reinforcement learning,(PPO) gives a score to every legal move
#    and we take the move with the highest score
#  safety: we saw that it would enter bad corridors even in clearly bad situations, so we added an "escape table" that we compute when the game starts. it knows for
#    every position of our pacman and an enemy ghost if the ghost can force a catch. if the network's
#    move walks into a forced catch by a ghost we can see and another move is safe, we play the safe
#    move with the best score instead

#  Loop breaker: if the game is tied or lost, almost over, and nothing has happened for a long time while one of our agents
#    just walks back and forth next to the border, we send it across the border through a different entrance
#    (before the escape check, so the escape table can still veto it)
#
#everything is computed as if we were the red team (home on the left). if we are blue we rotate the
#board 180 degrees and rotate the move back at the end, this way the network only had to learn one side
#the trained weights of the network are stored at the end of this file 
#



import base64
import itertools
from collections import deque
import numpy as np
from contest.capture_agents import CaptureAgent



#moves always have this number (0 to 4) everywhere in this file
ACTIONS = ('North', 'South', 'East', 'West', 'Stop')
ACTION_INDEX = {'North': 0, 'South': 1, 'East': 2, 'West': 3, 'Stop': 4}
STOP = 4
NUM_ACTIONS = 5

ACTION_STEPS = ((0, 1), (0, -1), (1, 0), (-1, 0), (0, 0))

# move number after rotating the board 180 degrees (blue team)
ROTATED_ACTION = (1, 0, 3, 2, 4)



# RULES GAME
# enemy visible if closer than this (manhattan distance) to one of our agents 
SIGHT_RANGE = 5
# The noisy distance we get is the real manhattan distance +- up to 6
SONAR_NOISE = 6
# moves a ghost stays scared after a capsule is eaten
SCARED_TIME = 40

# Distances are divided by this (so the numbers are more or less 0 to 1, better for the network)
DISTANCE_SCALE = 40.0

# small chance that an enemy we dont see got eaten and is back at its start (used by the tracker)
RESPAWN_PROBABILITY = 1e-3

# the board images of the network are 34 x 18 (size of the contest mazes), biiger maze gives a bigger img, a smaller maze gets filled with walls. the network was trained with this size
IMAGE_WIDTH = 34
IMAGE_HEIGHT = 18

#10 board images we give the network

# Images 0-1 never change during the game, 0 walls and 1 our half map
NUM_MAZE_IMAGES = 2
# Images 2-7 are 0/1 images of where things are, 
NUM_PIECE_IMAGES = 6
# images 8-9 are the probability maps of the enemies
NUM_BELIEF_IMAGES = 2
NUM_IMAGES = NUM_MAZE_IMAGES + NUM_PIECE_IMAGES + NUM_BELIEF_IMAGES #total 

# see FeatureEncoder.encode, 22 numbers about the whole game
NUM_GAME_NUMBERS = 22
#see FeatureEncoder.encode, 17 numbers about each move
NUM_MOVE_NUMBERS = 17


#Turn an engine grid (walls, food) into a numpy array of True/False indexed [x, y]
def grid_to_array(grid):
    # The engine Grid keeps its values in .data
    if hasattr(grid, 'data'):
        return np.array(grid.data, dtype=bool)

    return np.asarray(grid, dtype=bool)


#Maze information 
# everything about the maze that doesnt change during the game, seen as if we were red
# every square that is not a wall is a "cell" with a number from 0 to num_cells-1. most of the code uses
# these numbers instead of (x, y) bc then distances and neighbours are just a lookup in a table
class MazeInfo(object):
    def __init__(self, walls, is_red, distancer):
        # True where there is a wall, indexed [x, y]
        real_walls = grid_to_array(walls)
        width, height = real_walls.shape
        self.width = width
        self.height = height
        self.is_red = bool(is_red)

        #If we are blue rotate 180 degrees so our home is always on the left (this helps bc the nn would have to learn a lot more if not, simplifies it)
        if is_red:
            self.walls = real_walls
        else:
            self.walls = real_walls[::-1, ::-1]

        # our half, the engine gives red the columns with x < width // 2
        #after rotating, our half is the left half for both colours
        red_columns = np.arange(width) < (width // 2)
        if is_red:
            self.own_column = red_columns
        else:
            blue_columns = ~red_columns
            self.own_column = blue_columns[::-1]


        # number all the free squares: go column by column and inside each column from bottom to top
        # first free square we find is cell 0, the next one cell 1, etc...
        free_squares = []
        for x in range(width): #col
            for y in range(height): #row
                if not self.walls[x, y]:
                    free_squares.append((x, y))

        #cells[cell]=(x,y) of that cell
        self.cells = np.array(free_squares, dtype=np.int32)
        self.num_cells = len(self.cells)

        # Cell_index[x,y]=number of the cell, -1 if wall
        self.cell_index = -np.ones((width, height), dtype=np.int32)
        self.cell_index[self.cells[:, 0], self.cells[:, 1]] = np.arange(self.num_cells, dtype=np.int32)

        #Neighbour[cell,action]=cell we get to with that move, -1 if the move goes into a wall
        self.neighbour = -np.ones((self.num_cells, NUM_ACTIONS), dtype=np.int32)

        for action in range(NUM_ACTIONS):

            dx, dy = ACTION_STEPS[action]

            # move all the cells at the same time
            new_x = self.cells[:, 0] + dx
            new_y = self.cells[:, 1] + dy

            # dont look outside the board
            inside = (new_x >= 0) & (new_x < width) & (new_y >= 0) & (new_y < height)
            target = -np.ones(self.num_cells, dtype=np.int32)

            # a wall has cell_index -1 so moving into a wall also gives -1
            target[inside] = self.cell_index[new_x[inside], new_y[inside]]
            self.neighbour[:, action] = target

        #own_side[cell]=True if cell is on our half
        self.own_side = self.own_column[self.cells[:, 0]]

        # Distance[a, b] =length shortest path between cells a and b
        self.distance = self.copy_engine_distances(distancer)


        #border cells (the places where we cross)
        border = []
        for cell in range(self.num_cells):
            if not self.own_side[cell]:
                continue

            #only real moves, not stop
            for action in range(4):
                next_cell = self.neighbour[cell, action]
                if next_cell >= 0 and not self.own_side[next_cell]: #neighbor is on the other half
                    border.append(cell)
                    break

        self.border_cells = np.array(border, dtype=np.int32)

        #distance_home[cell]=steps to the closest border cell (0 if in our half)
        if len(border) > 0:
            nearest_border = self.distance[:, self.border_cells].min(axis=1) #closest frontier
            self.distance_home = np.where(self.own_side, 0, nearest_border).astype(np.float32)
        else:
            self.distance_home = np.zeros(self.num_cells, dtype=np.float32)

        self.compute_dead_ends()


        #how we think an enemy we dont see moves: it picks one of its legal moves (stop included)
        #with the same probability. motion[a, b]=probability of going from cell a to cell b in 1 move
        self.motion = np.zeros((self.num_cells, self.num_cells), dtype=np.float64)
        for cell in range(self.num_cells):
            # all the cells we can reach from here (stop included)
            targets = []
            for action in range(NUM_ACTIONS):
                if self.neighbour[cell, action] >= 0:
                    targets.append(self.neighbour[cell, action]) #where we can go

            for target in targets:
                self.motion[cell, target] += 1.0 / len(targets) #probability of going to that cell

        # images that never change: walls and our half
        self.maze_images = np.zeros((NUM_MAZE_IMAGES, width, height), dtype=np.float32)
        self.maze_images[0] = self.walls

        #Our half: 1 in every square of our columns
        self.maze_images[1] = self.own_column[:, None] * np.ones((1, height), dtype=np.float32)


    # copy the maze distances the engine computed (self.distancer of the agent) into our table
    # engine works with real positions, so  turn each cell back into its real position first
    def copy_engine_distances(self, distancer):
        real_positions = []
        for cell in range(self.num_cells):
            x, y = self.cells[cell]
            if self.is_red:
                real_positions.append((int(x), int(y)))
            else: #we need to rotate the cells, blue case
                real_positions.append((self.width - 1 - int(x), self.height - 1 - int(y)))

        distance = np.zeros((self.num_cells, self.num_cells), dtype=np.int16) #init 0
        for a in range(self.num_cells):
            for b in range(self.num_cells):
                distance[a, b] = distancer.get_distance(real_positions[a], real_positions[b]) #engine computed dist

        return distance


    # we need ot find corridors and pockets that only have one way out
    # we keep removing the cells that have at most 1 neighbour left what is left is the core of the maze (all the cells that are part of a loop)
    # removed cell:
    #   dead_end_depth[cell]=distance to the closest core cell (how deep it is inside the dead end)
    #   dead_end_exit[cell]=that core cell (the only way out)
    # core cells have depth 0 and are their own exit
    def compute_dead_ends(self):

        num_neighbours=(self.neighbour[:, :4] >= 0).sum(axis=1)
        removed= np.zeros(self.num_cells, dtype=bool)

        # Remove, start with ends of the corridors (0 or 1 neighbours)
        queue = deque(int(cell) for cell in np.where(num_neighbours <= 1)[0])
        while queue:
            cell = queue.popleft() #first one
            if removed[cell]:
                continue

            removed[cell] = True  #remove
            for neighbour in self.neighbour[cell, :4]:
                if neighbour >= 0 and not removed[neighbour]:
                    # neighbour lost one neighbour, if it now has 1 or less it is also part of the dead end
                    num_neighbours[neighbour] -= 1
                    if num_neighbours[neighbour] <= 1:
                        queue.append(int(neighbour))

        core = np.where(~removed)[0]
        self.dead_end_depth = np.zeros(self.num_cells, dtype=np.float32)
        self.dead_end_exit = np.arange(self.num_cells, dtype=np.int32)

        # If everything got removed or nothing did, there is nothing to do
        if len(core) > 0 and removed.any():
            distance_to_core = self.distance[:, core]
            self.dead_end_depth = np.where(removed, distance_to_core.min(axis=1), 0).astype(np.float32) #istance to the closest core cell
            nearest_core = core[distance_to_core.argmin(axis=1)] #the core cell that is closest to the removed cell
            self.dead_end_exit = np.where(removed, nearest_core, np.arange(self.num_cells)).astype(np.int32) #dead end cells exit through that core cell andcore cells are their own exit


    # ENGINE VIEW TO OUR VIEW (RED ONE)


    # engine position (x, y) -> our (x, y)
    def canonical_xy(self, position):
        #positions come as floats, so round them
        x = int(position[0] + 0.5)
        y = int(position[1] + 0.5)
        if self.is_red:
            return x, y

        return self.width - 1 - x, self.height - 1 - y #blue case


    #engine position x, y to cell number
    def cell_of(self, position):
        x, y = self.canonical_xy(position)
        return int(self.cell_index[x, y])


    # engine move name to our move number
    def canonical_action(self, action_name):
        action = ACTION_INDEX[action_name]
        if self.is_red:
            return action

        return ROTATED_ACTION[action] #blue case


    # our move number to engine move name
    def engine_action(self, action):
        if self.is_red:
            return ACTIONS[action]

        return ACTIONS[ROTATED_ACTION[action]] #blue cse


    #Manhattan distance from an engine position to every cell, used for what we can see and the sonar
    # we don't use the one given bc it doesn't do it for every cell, using numpy is much faster
    def manhattan_from(self, position):
        x, y = self.canonical_xy(position)
        return np.abs(self.cells[:, 0] - x) + np.abs(self.cells[:, 1] - y)



# OPPONENT TRACKER


# for each enemy, the probability that it is on each cell. both our agents share it
# every time one of our agents has to move we update it with everything the game tells us:
#   if we see an enemy we know exactly where it is, prob 1 its cell
#   an enemy we dont see is NOT close to any of our agents
#   the noisy sonar distance from the agent that is moving now (error of +-6)
#   if the enemy is a pacman it is on our half, if it is a ghost it is on its own half
#   turn order. only the enemies that moved since our last move take a random step
#   if food or a capsule we defend disappears, the enemy that just moved ate it there
#   if food we defend reappears, an enemy carrying food got eaten and is back at its start
class OpponentTracker(object):
    def __init__(self, maze, team, opponents, start_cells, game_length):

        self.maze = maze
        self.team = list(team)
        self.opponents = list(opponents)
        self.game_length = game_length

        #Enemy start cell
        self.start_cell = {}

        # enemy index: probof each cell
        self.probability = {}

        # enemy index: did we see it last update?
        self.visible = {}

        #enemy index:food it was carrying last update
        self.previous_carrying = {}

        for opponent in self.opponents: #for each enemic
            self.start_cell[opponent] = start_cells[opponent]

            #at the start of the game every enemy is at its start cell for sure
            probability = np.zeros(maze.num_cells)
            probability[start_cells[opponent]] = 1.0
            self.probability[opponent] = probability
            self.visible[opponent] = False
            self.previous_carrying[opponent] = 0

        #Index of the agent that made the first move of the game
        self.first_mover = None

        #how many moves of the game we already took into account
        self.moves_seen = 0
        self.previous_defended_food = None
        self.previous_defended_capsules = None


    #eenemy moves and we didnt see, so we spread its probability over the moves it could make
    def random_step(self, opponent):
        start = self.start_cell[opponent]

        # small chance it got eaten before and went back to its start (before step)
        probability = self.probability[opponent] * (1.0 - RESPAWN_PROBABILITY)
        probability[start] += RESPAWN_PROBABILITY

        # the step : multiply by the motion matrix,  prob of being in cell b before the step * prob of going from b to a
        probability = probability.dot(self.maze.motion)

        # Eaten during this move (after step)
        probability *= (1.0 - RESPAWN_PROBABILITY)
        probability[start] += RESPAWN_PROBABILITY
        self.probability[opponent] = probability


    def update(self, state, my_index):
        maze = self.maze


        # WHICH ENEMIES MOVED
        # which enemies moved since our last move? the engine counts the moves left down by 1 every move
        # and the agents always move in the same order (0-1-2-3-0-...)
        moves_made = self.game_length-state.data.timeleft

        #  First time we can work out who started the game
        if self.first_mover is None:
            self.first_mover = (my_index - moves_made) % 4

        movers = []

        # Go through all the moves we havent processed yet
        for move_number in range(self.moves_seen, moves_made):
            mover = (self.first_mover + move_number) % 4

            # only enemies are in the probability dict, our own moves are skipped
            if mover in self.probability:
                self.random_step(mover)
                movers.append(mover)

        self.moves_seen = moves_made


        # FOOD AND CAPSULES our half now (compare them to last time)
        food = grid_to_array(state.data.food)
        if not maze.is_red: #blue case
            food = food[::-1, ::-1]



        food_on_cells = food[maze.cells[:, 0], maze.cells[:, 1]]
        defended_food = food_on_cells & maze.own_side #our food
        defended_capsules = set() 
        for capsule in state.data.capsules:
            cell = maze.cell_of(capsule)
            if maze.own_side[cell]:
          
                defended_capsules.add(cell)

        #Cells where our food or a capsule disappeared since last time
        eaten_cells = []
        food_reappeared = False

        # The first update there is nothing to compare to
        if self.previous_defended_food is not None:
            eaten_cells = list(np.where(self.previous_defended_food & ~defended_food)[0])

            for cell in self.previous_defended_capsules:

                if cell not in defended_capsules:
                    eaten_cells.append(cell)

            # Food only appears when a pacman carrying food is eaten (it drops it)
            food_reappeared = bool((defended_food & ~self.previous_defended_food).any())

        self.previous_defended_food = defended_food
        self.previous_defended_capsules = defended_capsules


        #CELLS THAT ONE OF OUR AGENTS CAN SEE RIGHT NOW
        seen_cells = np.zeros(maze.num_cells, dtype=bool)
        for teammate in self.team:
            position = state.get_agent_position(teammate)
            if position is not None:
                seen_cells |= maze.manhattan_from(position) <= SIGHT_RANGE

        my_manhattan = maze.manhattan_from(state.get_agent_position(my_index))

        #noisy distances to every agent (measured from the agent that is moving now)
        sonar = state.get_agent_distances()

        for opponent in self.opponents:
            agent_state = state.data.agent_states[opponent]
            position = state.get_agent_position(opponent)
            carrying = agent_state.num_carrying

            # Dead?it got eaten if food came back, it was carrying food before, now it carries none and its a ghost again
            was_eaten = (food_reappeared and self.previous_carrying[opponent] > 0 and carrying == 0
                         and not agent_state.is_pacman)

            self.previous_carrying[opponent] = carrying

            # If we see it we know exactly where it is
            if position is not None:
                probability = np.zeros(maze.num_cells)
                probability[maze.cell_of(position)] = 1.0
                self.probability[opponent] = probability
                self.visible[opponent] = True
                continue

            self.visible[opponent] = False

            #Possible[cell]=True if cell agrees with what we see: we cant see it, its on the right half
            #pacman in our half, ghost in their half and its close  to the sonar distance, can no be mora than 6
            possible = (~seen_cells) & (maze.own_side == bool(agent_state.is_pacman))
            if sonar is not None and len(sonar) > opponent and sonar[opponent] is not None:
                possible &= np.abs(my_manhattan - sonar[opponent]) <= SONAR_NOISE

            probability = self.probability[opponent]
            if was_eaten:
                # it got eaten during our teammates move so its at its start cell, and if it moved after that it could also be one step away
                probability = np.zeros(maze.num_cells)
                probability[self.start_cell[opponent]] = 1.0
                if opponent in movers:
                    probability = probability + probability.dot(maze.motion)
            elif opponent in movers and len(movers) == 1: 
                # It was the only enemy that moved: if exactly one possible cell lost its food/capsule then the enemy is there
                eaten_here = []
                for cell in eaten_cells:
                    if possible[cell]:
                        eaten_here.append(cell)

                if len(eaten_here) == 1:
                    probability = np.zeros(maze.num_cells)
                    probability[eaten_here[0]] = 1.0


            #Remove the impossible cells and make it sum to 1 again
            probability = probability * possible
            total = probability.sum() 
            if total <= 0:
                #what we see doesnt agree with our map, start again from "any possible cell"
                #with some extra weight on the start cell
                probability = possible.astype(np.float64)
                probability[self.start_cell[opponent]] *= 10.0 #if dead without seen, it is more likely to be at its start cell
                total = probability.sum()

                # still nothing, just any cell on the right half
                if total <= 0:
                    probability = (maze.own_side == bool(agent_state.is_pacman)).astype(np.float64)
                    total = max(probability.sum(), 1.0)

            self.probability[opponent] = probability / total             #normalize

# FEATURES (game state -> numbers for the network)


# probabilities have to be values from 0 to 255 for the network images
# the square root makes small probabilities easier to see. the network was trained with these rounded
# values so we have to round exactly the same way
def belief_to_image_values(probability):
    return np.round(255.0 * np.sqrt(np.clip(probability, 0.0, 1.0))).astype(np.uint8)


#the input of the network for one turn (red case )
class Features(object):
    def __init__(self):
        # (6, width, height) True/False: food, capsules, this agent, teammate
        self.piece_images = None

        # (2, width, height) 0-255: probability maps of the 2 enemies
        self.belief_images = None

        #(22,) numbers about the whole game
        self.game_numbers = None

        #(5, 17) numbers about each move, one row per move
        self.move_numbers = None

        # (5,) True if the move is legal
        self.legal = None

        # (x, y) of this agent
        self.my_xy = None

        # (5, 2) the (x, y) each move takes us to (illegal moves stay in place)
        self.destination_xy = None


# has the maze info and the opponent tracker of our team, and makes the features every move
class FeatureEncoder(object):
    def __init__(self, initial_state, team, is_red, distancer):
        self.is_red = bool(is_red)
        self.maze = MazeInfo(initial_state.data.layout.walls, is_red, distancer)
        self.team = sorted(team) #we need to know which of our 2 agents is the first and which is the second
        num_agents = initial_state.get_num_agents()

        #the enemies are the agents that are not in our team
        self.opponents = []
        for index in range(num_agents):
            if index not in self.team:
                self.opponents.append(index)

        #moves in the whole game (all agents together), the engine counts it down in timeleft
        self.game_length = int(initial_state.data.timeleft)
        start_cells = {}
        for index in range(num_agents):
            start_cells[index] = self.maze.cell_of(initial_state.get_initial_agent_position(index))

        self.tracker = OpponentTracker(self.maze, self.team, self.opponents, start_cells, self.game_length)

        #food on each side at the start (to give the network how much food is left as a fraction)
        total_food = float(grid_to_array(initial_state.data.layout.food).sum())
        self.half_food = max(total_food / 2.0, 1.0)


    def encode(self, state, my_index):
        maze = self.maze
        distance = maze.distance
        cells = maze.cells


        # First update where we think the enemies are
        self.tracker.update(state, my_index)

        if my_index == self.team[0]:
            mate_index = self.team[1]
        else:
            mate_index = self.team[0]

        opponent_a, opponent_b = self.opponents


        # BOARD IMG 2-7 WHERE THINGS ARE
        food = grid_to_array(state.data.food)
        if not maze.is_red:
            food = food[::-1, ::-1]

        own_half = maze.own_column[:, None]
        pieces = np.zeros((NUM_PIECE_IMAGES, maze.width, maze.height), dtype=bool)

        #food we defend
        pieces[0] = food & own_half

        # food we can eat
        pieces[1] = food & ~own_half

        #we also keep the cells of the capsules we can eat for the move numbers later
        attack_capsule_cells = []
        for capsule in state.data.capsules:
            x, y = maze.canonical_xy(capsule)
            if maze.own_column[x]:
                # capsule we defend
                pieces[2, x, y] = True
            else:
                #capsule we can eat
                pieces[3, x, y] = True
                attack_capsule_cells.append(int(maze.cell_index[x, y]))

        attack_capsule_cells = np.array(attack_capsule_cells, dtype=np.int32)
        my_state = state.data.agent_states[my_index]
        mate_state = state.data.agent_states[mate_index]
        my_xy = maze.canonical_xy(my_state.get_position())
        mate_xy = maze.canonical_xy(mate_state.get_position())
        pieces[4][my_xy] = True
        pieces[5][mate_xy] = True


        # IMG 8-9 (probability maps of the enemies) 
        beliefs = np.zeros((NUM_BELIEF_IMAGES, maze.width, maze.height), dtype=np.uint8)
        beliefs[0][cells[:, 0], cells[:, 1]] = belief_to_image_values(self.tracker.probability[opponent_a])
        beliefs[1][cells[:, 0], cells[:, 1]] = belief_to_image_values(self.tracker.probability[opponent_b])


        # 22 NUMBERS ABOUT THE WHOLE GAME 
        # the engine score is from red's point of view, so for blue we flip it
        if self.is_red:
            score_sign = 1.0
        else:
            score_sign = -1.0


        my_cell = int(maze.cell_index[my_xy])
        mate_cell = int(maze.cell_index[mate_xy])
        state_a = state.data.agent_states[opponent_a]
        state_b = state.data.agent_states[opponent_b]
        food_to_eat = pieces[1].sum()
        food_to_defend = pieces[0].sum()


        # every number is divided by something so they are all more or less between 0 and 1
        game_numbers = np.array([
            #how much we are winning by
            score_sign * state.data.score / 20.0,
            # time left
            state.data.timeleft / float(self.game_length),
            #Food carried by the pavman, the teammate, enemy A and enemy B
            my_state.num_carrying / 10.0,
            mate_state.num_carrying / 10.0,
            state_a.num_carrying / 10.0,
            state_b.num_carrying / 10.0,
            # Time left being scared for me, my teammate, enemy A and enemy B
            my_state.scared_timer / float(SCARED_TIME),
            mate_state.scared_timer / float(SCARED_TIME),
            state_a.scared_timer / float(SCARED_TIME),
            state_b.scared_timer / float(SCARED_TIME),
            #am I our first agent or our second agent? (so the two can play differently)
            1.0 if my_index == self.team[0] else 0.0,
            1.0 if my_index == self.team[1] else 0.0,
            # is a pacman: me, my teammate, enemy A, enemy B
            float(my_state.is_pacman),
            float(mate_state.is_pacman),
            float(state_a.is_pacman),
            float(state_b.is_pacman),
            # can we see enemy A, enemy B
            float(self.tracker.visible[opponent_a]),
            float(self.tracker.visible[opponent_b]),


            # how much food is left to eat and to defend
            food_to_eat / self.half_food,
            food_to_defend / self.half_food,
            # My distance to our half
            maze.distance_home[my_cell] / DISTANCE_SCALE,
            # distance to my teammate
            min(distance[my_cell, mate_cell], 200) / DISTANCE_SCALE,
        ], dtype=np.float32)


        # 17 NUMBERS ABOUT EACH OF 5 MOVES

        # wich of the 5 moves are legal 
        legal = np.zeros(NUM_ACTIONS, dtype=bool)
        for action_name in state.get_legal_actions(my_index):
            legal[maze.canonical_action(action_name)] = True

        #Cell numbers of the food we can eat
        food_to_eat_cells = np.where(pieces[1][cells[:, 0], cells[:, 1]])[0]

        # Distance from a cell to the closest of the targets 
        def distance_to_nearest(targets, cell):
            if len(targets) == 0:
                return DISTANCE_SCALE

            return float(distance[cell, targets].min())


        # enemies we see that can eat us and that we can eat
        # only the ones we see, the ones we dont see are only in the probability maps (too unsure for this)
        threats = []
        prey = []
        for opponent in (opponent_a, opponent_b):
            if not self.tracker.visible[opponent]:
                continue


            opponent_state = state.data.agent_states[opponent]
            opponent_cell = maze.cell_of(opponent_state.get_position())

            # a ghost that can eat our pacman (not scared, or almost not scared anymore)
            # (<= 2 and not 0 bc by the time we get there it wont be scared anymore)
            if not opponent_state.is_pacman and opponent_state.scared_timer <= 2:
                threats.append(opponent_cell)

            # a pacman can eat us if we are a scared ghost
            if opponent_state.is_pacman and my_state.scared_timer > 0:
                threats.append(opponent_cell)

            # a pacman our ghost can eat
            if opponent_state.is_pacman and my_state.scared_timer == 0:
                prey.append(opponent_cell)

            #a scared gost our pacman can eat
            elif not opponent_state.is_pacman and opponent_state.scared_timer > 2:
                prey.append(opponent_cell)

        # chance that some enemy is on each cell
        opponent_probability = self.tracker.probability[opponent_a] + self.tracker.probability[opponent_b]

        move_numbers = np.zeros((NUM_ACTIONS, NUM_MOVE_NUMBERS), dtype=np.float32)
        destination_xy = np.zeros((NUM_ACTIONS, 2), dtype=np.int32)

        #distances from where we are now, to see if each move gets closer or further
        food_distance_now = distance_to_nearest(food_to_eat_cells, my_cell)
        capsule_distance_now = distance_to_nearest(attack_capsule_cells, my_cell)
        home_distance_now = maze.distance_home[my_cell]
        for action in range(NUM_ACTIONS):
            #The cell this move takes us to (stop, a wall or an illegal move = we stay here)
            destination = int(maze.neighbour[my_cell, action])
            if not legal[action] or destination < 0:
                destination = my_cell

            destination_xy[action] = cells[destination]

            # Illegal moves keep all their numbers at 0 (the network never picks them anyway)
            if not legal[action]:
                continue

            food_distance = distance_to_nearest(food_to_eat_cells, destination)
            capsule_distance = distance_to_nearest(attack_capsule_cells, destination)
            home_distance = maze.distance_home[destination]
            lands_on_own_half = bool(maze.own_side[destination])

            # we can get eaten where we land if we are a pacman there or if we are a scared ghost
            can_be_eaten = (not lands_on_own_half) or my_state.scared_timer > 0

            # no threat = as far as possible
            threat_distance = DISTANCE_SCALE
            trapped = 0.0
            if threats and can_be_eaten:
                threat_distance = min(float(distance[threat, destination]) for threat in threats)
                if maze.dead_end_depth[destination] > 0:
                    #inside a dead end: we are trapped if a threat can get to the exit before we get out
                    exit_cell = maze.dead_end_exit[destination]
                    threat_to_exit = min(float(distance[threat, exit_cell]) for threat in threats)
                    if threat_to_exit <= maze.dead_end_depth[destination] + 1:
                        trapped = 1.0

            destination_x, destination_y = cells[destination]

            # the 17 numbers, the order has to be the same as in training
            move_numbers[action] = (
                #is it stop
                1.0 if action == STOP else 0.0,
                # distance to the closest food, and if it gets closer (-1) or further (+1)
                food_distance / DISTANCE_SCALE,
                np.sign(food_distance - food_distance_now),
                # Same for the closest capsule
                capsule_distance / DISTANCE_SCALE,
                np.sign(capsule_distance - capsule_distance_now),
                #same for our half
                home_distance / DISTANCE_SCALE,
                np.sign(home_distance - home_distance_now),
                #how deep inside a dead end we end up
                maze.dead_end_depth[destination] / 10.0,
                #do we eat food, do we eat a capsule
                1.0 if pieces[1][destination_x, destination_y] else 0.0,
                1.0 if pieces[3][destination_x, destination_y] else 0.0,
                # do we end on our half
                1.0 if lands_on_own_half else 0.0,
                #distance to the closest threat
                min(threat_distance, DISTANCE_SCALE) / DISTANCE_SCALE,
                #do we walk into a trap
                trapped,
                #do we end right next to a threat
                1.0 if threat_distance <= 1 else 0.0,
                # do we eat an enemy
                1.0 if destination in prey else 0.0,
                #Chance that an enemy is where we land
                min(float(opponent_probability[destination]), 1.0),
                #distance to our teammate after the move
                min(float(distance[mate_cell, destination]), 200.0) / DISTANCE_SCALE,
            )


        #Put everything together for the network
        features = Features()
        features.piece_images = pieces
        features.belief_images = beliefs

        # the training data saved these numbers as 16 bit floats, so we round them the same way here
        # so the network sees exactly the same values it was trained with
        features.game_numbers = game_numbers.astype(np.float16).astype(np.float32)
        features.move_numbers = move_numbers.astype(np.float16).astype(np.float32)
        features.legal = legal
        features.my_xy = np.array(cells[my_cell], dtype=np.int32)
        features.destination_xy = destination_xy
        return features


# Copy (C, width, height) images into the top left corner of bigger (C, canvas_width, canvas_height) ones
# the network was trained on 34 x 18 so a smaller maze is put in the corner and the rest filled
def place_on_canvas(images, canvas_width, canvas_height, fill):
    # everything outside the maze gets the fill value
    canvas = np.full((images.shape[0], canvas_width, canvas_height), fill, dtype=images.dtype)
    canvas[:, :images.shape[1], :images.shape[2]] = images
    return canvas


# Neural network
#board images (10 x 34 x 18) -> convolution + 5 residual blocks -> 32 numbers for each cell
#then for each move: those numbers on my cell and on the cell we go to, averages and max over the maze,
#the 22 game numbers and the 17 move numbers (167 total) -> 128 -> 64 -> 1 = score of the move
#same weights for every move so it learns what makes a move good, not "north is good".
#trained with pytorch, here its in numpy bc the contest has no torch

# score of the illegal moves
ILLEGAL_SCORE = np.float32(-1e9)


class PolicyNetwork(object):
    #Weights: {layer name: float32 array}, settings: the sizes of the network (saved when we trained it)
    def __init__(self, weights, settings):
        self.weights = weights

        #how many layers of each kind (from NETWORK_SETTINGS at the end)
        self.num_conv_layers = len(settings['conv'])
        self.num_residual_blocks = int(settings['res_blocks'])

        # hidden layers + the output layer
        self.num_dense_layers = len(settings['actor_hidden']) + 1


    # 3x3 convolution with zero padding (same size output), done as one big matrix multiplication:
    # every cell gets the 3x3 square around it as a column, then we multiply by the kernel
    @staticmethod
    def convolution(images, kernel, bias, relu=True):
        in_channels, width, height = images.shape
        out_channels = kernel.shape[0]

        #add a border of zeros so the cells on the edge also have a full 3x3 square
        padded = np.zeros((in_channels, width + 2, height + 2), dtype=np.float32)
        padded[:, 1:width + 1, 1:height + 1] = images

        # columns[c, dx, dy, x, y] = input channel c at (x + dx - 1, y + dy - 1)
        columns = np.empty((in_channels, 3, 3, width, height), dtype=np.float32)
        for dx in range(3):
            for dy in range(3):
                columns[:, dx, dy] = padded[:, dx:dx + width, dy:dy + height]

        #The multiplication: (C_out, C_in * 9) x (C_in * 9, all cells) = (C_out, all cells)
        output = kernel.reshape(out_channels, in_channels * 9).dot(columns.reshape(in_channels * 9, width * height))
        output += bias[:, None]
        if relu:
            # ReLU: negative numbers become 0
            np.maximum(output, 0, out=output)

        return output.reshape(out_channels, width, height)


    #Score of each of the 5 moves (higher is better)
    def move_scores(self, images, maze_mask, features):
        weights = self.weights


        #map reader: the convolutions over the board images
        feature_map = images.astype(np.float32)
        for layer in range(self.num_conv_layers):
            feature_map = self.convolution(feature_map, weights['conv%d.w' % layer], weights['conv%d.b' % layer])

        # Residual blocks: 2 convolutions and then add what we had before (helps training deeper networks)
        for block in range(self.num_residual_blocks):
            inner = self.convolution(feature_map, weights['res%d.0.w' % block], weights['res%d.0.b' % block])
            inner = self.convolution(inner, weights['res%d.1.w' % block], weights['res%d.1.b' % block], relu=False)
            feature_map = np.maximum(feature_map + inner, 0)


        #summaries of the whole maze: average and maximum over the squares inside the maze
        channels = feature_map.shape[0]
        num_maze_squares = max(float(maze_mask.sum()), 1.0)
        masked = feature_map * maze_mask[None]
        average = masked.reshape(channels, -1).sum(axis=1) / num_maze_squares
        maximum = masked.reshape(channels, -1).max(axis=1)

        # what the map reader says about my cell and about the cell each move takes us to
        at_my_cell = feature_map[:, features.my_xy[0], features.my_xy[1]]
        at_destination = feature_map[:, features.destination_xy[:, 0], features.destination_xy[:, 1]].T

        #one row of 167 numbers for each move, everything is the same for all moves except the
        #destination part and the move numbers
        rows = np.concatenate([
            np.repeat(at_my_cell[None], NUM_ACTIONS, axis=0),
            at_destination,
            np.repeat(average[None], NUM_ACTIONS, axis=0),
            np.repeat(maximum[None], NUM_ACTIONS, axis=0),
            np.repeat(features.game_numbers[None], NUM_ACTIONS, axis=0),
            features.move_numbers,
        ], axis=1).astype(np.float32)


        # Move scorer: fully connected layers with ReLU in between (not after the last one)
        hidden = rows
        for layer in range(self.num_dense_layers):
            hidden = hidden.dot(weights['actor%d.w' % layer].T) + weights['actor%d.b' % layer]
            if layer < self.num_dense_layers - 1:
                np.maximum(hidden, 0, out=hidden)

        # one score per move
        scores = hidden[:, 0].astype(np.float32)

        # Illegal moves can never be the best
        scores[~features.legal] = ILLEGAL_SCORE
        return scores


# we build the network from the weights stored at the end of this file
# (they are inside the file as text bc the contest only takes one file, no .npz next to it)
def load_network():
    weights = {}
    for name in NETWORK_WEIGHTS:
        shape, text = NETWORK_WEIGHTS[name]

        #Base64 text -> the bytes of the numbers (float32, little endian "<f4") -> array with the layer's shape
        numbers = np.frombuffer(base64.b64decode(text), dtype='<f4')
        weights[name] = numbers.reshape(shape).astype(np.float32)

    return PolicyNetwork(weights, NETWORK_SETTINGS)



# ESCAPE  TABLE


#our pacman on the enemy half vs 1 ghost: can the ghost catch us whatever we do?
#we solve it backwards for every (pacman cell, ghost cell): positions where the ghost catches us are lost,
#then with us to move its lost if ALL our moves are lost, with the ghost to move its lost if ONE of its
#moves is lost. repeat untilll nothing changes. one table per set of capsules left.
#exact but only 1 ghost at a time (with 2 we check both). A search with both ghosts together didnt help


class EscapeTable(object):
    def __init__(self, maze, capsule_cells):
        # Give the cells of the enemy half their own numbers 0..n-1  so the tables are n x n
        enemy_half_cells = np.where(~maze.own_side)[0]
        n = len(enemy_half_cells)
        self.local_number = -np.ones(maze.num_cells, dtype=np.int64)
        self.local_number[enemy_half_cells] = np.arange(n)
        capsule_cells = set(int(cell) for cell in capsule_cells)

        #for each local cell and move: where the pacman and the ghost end up, and if that pacman move is
        #safe (our half or a capsule). A move into a wall stays in place. Tshe ghost cant cross to our
        #half so that ghost move also stays in place
        pacman_next = np.zeros((n, NUM_ACTIONS), dtype=np.int64)
        pacman_move_is_safe = np.zeros((n, NUM_ACTIONS), dtype=bool)
        ghost_next = np.zeros((n, NUM_ACTIONS), dtype=np.int64)
        for local in range(n):
            cell = enemy_half_cells[local]
            for action in range(NUM_ACTIONS):
                target = int(maze.neighbour[cell, action])

                # wall
                if target < 0:
                    pacman_next[local, action] = local
                    ghost_next[local, action] = local

                #crosses to our half: the pacman is safe (pacman_next doesnt matter then)
                elif maze.own_side[target]:
                    pacman_next[local, action] = local
                    pacman_move_is_safe[local, action] = True
                    ghost_next[local, action] = local

                # normal move inside the enemy half
                else:
                    pacman_next[local, action] = self.local_number[target]
                    pacman_move_is_safe[local, action] = target in capsule_cells
                    ghost_next[local, action] = self.local_number[target]

        # all the tables below are indexed [pacman local cell, ghost local cell]
        all_cells = np.arange(n)

        #Pacman_walks_into_ghost[action][p, g]: that pacman move steps onto the ghost (and isnt safe)
        pacman_walks_into_ghost = []

        # ghost_walks_onto_pacman[action][p, g]: that ghost move steps onto the pacman
        ghost_walks_onto_pacman = []
        for action in range(NUM_ACTIONS):
            pacman_walks_into_ghost.append((pacman_next[:, action][:, None] == all_cells[None, :])
                                           & ~pacman_move_is_safe[:, action][:, None])

            ghost_walks_onto_pacman.append(ghost_next[:, action][None, :] == all_cells[:, None])


        # Lost_if_ghost_moves[p, g]: the ghost moves next and it can force a catch
        # to start: the positions where the ghost can catch us right away (its next to us)
        lost_if_ghost_moves = np.zeros((n, n), dtype=bool)
        for action in range(NUM_ACTIONS):
            lost_if_ghost_moves |= ghost_walks_onto_pacman[action]

        #Lost_if_pacman_moves[p, g]: the pacman moves next and every move loses
        lost_if_pacman_moves = np.zeros((n, n), dtype=bool)

        # We do the whole table at once with numpy instead of one position at a time (much faster)
        # each round looks 1 move further ahead, usually it stops after a few dozen rounds
        self.rounds = 0
        while True:
            self.rounds += 1


            # Pacman to move: lost if every move is not safe and walks into the ghost or into a position
            # that is lost when the ghost moves next
            new_lost_if_pacman_moves = np.ones((n, n), dtype=bool)
            for action in range(NUM_ACTIONS):
                lost_after_this_move = (pacman_walks_into_ghost[action]
                                        | lost_if_ghost_moves[pacman_next[:, action], :])

                new_lost_if_pacman_moves &= ~pacman_move_is_safe[:, action][:, None] & lost_after_this_move

            # Ghost to move: lost if some ghost move catches the pacman or goes to a position that is lost
            # when the pacman moves next
            new_lost_if_ghost_moves = lost_if_ghost_moves.copy()
            for action in range(NUM_ACTIONS):
                new_lost_if_ghost_moves |= (ghost_walks_onto_pacman[action]
                                            | new_lost_if_pacman_moves[:, ghost_next[:, action]])

            #Stop when a round doesnt mark anything new
            nothing_changed = ((new_lost_if_ghost_moves == lost_if_ghost_moves).all()
                               and (new_lost_if_pacman_moves == lost_if_pacman_moves).all())

            lost_if_pacman_moves = new_lost_if_pacman_moves
            lost_if_ghost_moves = new_lost_if_ghost_moves
            if nothing_changed:
                break

        self.lost_if_pacman_moves = lost_if_pacman_moves
        self.lost_if_ghost_moves = lost_if_ghost_moves


    #Our pacman just moved to pacman_cell (on the enemy half) and the ghost moves next: can it catch us?
    def caught_after_move(self, pacman_cell, ghost_cell):
        # We walked right into it
        if pacman_cell == ghost_cell:
            return True

        # Look it up in the table (with the local numbers of the enemy half)
        return bool(self.lost_if_ghost_moves[self.local_number[pacman_cell], self.local_number[ghost_cell]])


#keeps the escape tables for every set of enemy capsules left, and checks our moves with them
class EscapeChecker(object):
    def __init__(self, maze, enemy_capsule_cells):
        self.maze = maze

        # set of capsules left -> its table
        self.tables = {}
        capsules = sorted(int(cell) for cell in enemy_capsule_cells)

        #Build all the tables now (we have 15 s at the start and each one takes a few milliseconds)
        #with more than 3 capsules there would be too many sets, then we build them when we need them
        if len(capsules) <= 3:
            #every subset of the capsules: none, each one alone, each pair, etc
            for size in range(len(capsules) + 1):
                for remaining in itertools.combinations(capsules, size):
                    self.tables[frozenset(remaining)] = EscapeTable(maze, remaining)


    #the table for the capsules that are left 
    def table_for(self, capsule_cells):
        key = frozenset(int(cell) for cell in capsule_cells)
        if key not in self.tables:
            self.tables[key] = EscapeTable(self.maze, key)

        return self.tables[key]


    # unsafe[action] = True if that move lets one of the ghosts force a catch
    def unsafe_moves(self, my_cell, legal, ghost_cells, capsule_cells):
        maze = self.maze

        #the table for the capsules that are still there right now
        table = self.table_for(capsule_cells)
        capsule_cells = set(int(cell) for cell in capsule_cells)
        unsafe = np.zeros(NUM_ACTIONS, dtype=bool)
        for action in range(NUM_ACTIONS):
            if not legal[action]:
                continue

            # where the move takes us (a wall = we stay)
            destination = int(maze.neighbour[my_cell, action])
            if destination < 0:
                destination = my_cell

            # going home or eating a capsule is always safe
            if maze.own_side[destination] or destination in capsule_cells:
                continue

            # Unsafe if any of the ghosts can catch us from there
            for ghost_cell in ghost_cells:
                if table.caught_after_move(destination, ghost_cell):
                    unsafe[action] = True
                    break

        return unsafe


# Cells of the capsules on the enemy half (the ones our pacman can eat)
def enemy_capsule_cells(maze, state):
    cells = []
    for capsule in state.data.capsules:
        cell = maze.cell_of(capsule)
        if not maze.own_side[cell]:
            cells.append(cell)

    return cells


def create_team(first_index, second_index, is_red, **unused_options):
    # both agents get the same shared object (same network, same tracker, same escape tables)
    shared = TeamShared()
    return [DeepClaniolAgent(first_index, shared), DeepClaniolAgent(second_index, shared)]


# What our 2 agents share during a game: the network, the features (maze info and opponent tracker)
# and the escape tables
class TeamShared(object):
    def __init__(self):
        self.network = load_network()

        # these are made in setup bc we need the game state for them
        self.encoder = None
        self.escape = None
        self.maze_images = None
        self.maze_mask = None
        self.canvas_width = None
        self.canvas_height = None

        #for the loop breaker, shared by both agents
        self.loop_score = None
        self.quiet_decisions = 0
        self.invasions = []


    # Both agents call this at the start of the game but only the first call does the work
    def setup(self, game_state, index, distancer):
        if self.encoder is not None:
            return

        # which team are we and who is on it
        is_red = game_state.is_on_red_team(index)
        if is_red:
            team = game_state.get_red_team_indices()
        else:
            team = game_state.get_blue_team_indices()

        self.encoder = FeatureEncoder(game_state, team, is_red, distancer)
        maze = self.encoder.maze

        # the network images are at least 34 x 18, squares outside the maze count as walls
        self.canvas_width = max(IMAGE_WIDTH, maze.width)
        self.canvas_height = max(IMAGE_HEIGHT, maze.height)
        self.maze_images = place_on_canvas(maze.maze_images, self.canvas_width, self.canvas_height, 0)

        # outside the maze = wall (image 0), like in training
        self.maze_images[0, maze.width:, :] = 1.0
        self.maze_images[0, :, maze.height:] = 1.0

        # 1 inside the maze, 0 outside (for the averages of the network)
        self.maze_mask = np.zeros((self.canvas_width, self.canvas_height), dtype=np.float32)
        self.maze_mask[:maze.width, :maze.height] = 1.0

        # build the escape tables now (we have 15 s at the start, the tables take well under 1 s)
        self.escape = EscapeChecker(maze, enemy_capsule_cells(maze, game_state))


    # the 10 board images on the network canvas as float32 (the probability maps go from 0-255 to 0-1)
    def network_images(self, features):
        # images 0-1 never change, 2-7 and 8-9 change every move
        pieces = place_on_canvas(features.piece_images, self.canvas_width, self.canvas_height, False)
        beliefs = place_on_canvas(features.belief_images, self.canvas_width, self.canvas_height, 0)
        images = np.empty((NUM_IMAGES, self.canvas_width, self.canvas_height), dtype=np.float32)
        images[:NUM_MAZE_IMAGES] = self.maze_images
        images[NUM_MAZE_IMAGES:NUM_MAZE_IMAGES + NUM_PIECE_IMAGES] = pieces
        images[NUM_MAZE_IMAGES + NUM_PIECE_IMAGES:] = beliefs.astype(np.float32) * (1.0 / 255.0)
        return images


class DeepClaniolAgent(CaptureAgent):
    def __init__(self, index, shared):
        CaptureAgent.__init__(self, index)

        #the object both agents share
        self.shared = shared

        # for the loop breaker (we had many games lost becuase the pacmans would get stuck in a loop so we tried to break it)
        self.loop_history = []
        self.loop_gate = None
        self.loop_food = None
        self.loop_steps = 0


    def register_initial_state(self, game_state):
        # The engine's CaptureAgent computes the maze distance between all pairs of
        # squares (self.distancer), we copy them into our own table in MazeInfo
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)
        self.shared.setup(game_state, self.index, self.distancer)


    # the engine calls this every turn (we have 1 s, we take a few ms)
    def get_action(self, game_state):
        try:
            return self.choose_move(game_state)
        except Exception:
            # If something goes wrong we dont crash, we just stay where we are
            legal = game_state.get_legal_actions(self.index)
            if 'Stop' in legal:
                return 'Stop'

            return legal[0]


    def choose_move(self, game_state):
        shared = self.shared

        # Game state -> features -> images -> score of each move
        features = shared.encoder.encode(game_state, self.index)
        images = shared.network_images(features)
        scores = shared.network.move_scores(images, shared.maze_mask, features)

        # the move the network likes the most
        action = int(np.argmax(scores))

        #the loop breaker can send us accross the border through another entrance
        action = self.break_loop(game_state, features, scores, action)

        #the escape table can change it if it walks into a forced catch
        action = self.escape_check(game_state, features, scores, action)

        # Back to the engine's move name (rotated back if we are blue)
        return shared.encoder.maze.engine_action(action)


    #When the game is stuck (nothing happens, we are not winning) the agent goes through another entrance
    #why: 6 of our tournament games ended 0-0 walking back and forth at the border, the network never
    #learned to try somewhere else. it wins a lot of those draws now and almost never changes other games
    def break_loop(self, game_state, features, scores, action):
        shared = self.shared
        maze = shared.encoder.maze
        my_cell = maze.cell_of(game_state.data.agent_states[self.index].get_position())

        #score from our point of view
        score = game_state.data.score
        if not maze.is_red:
            score = -score

        # both agents update these every move
        changed = shared.loop_score is not None and score != shared.loop_score
        shared.loop_score = score
        if changed:
            shared.quiet_decisions = 0
        else:
            shared.quiet_decisions += 1

        #is an enemy on our half right now
        invaded = False
        for opponent in shared.encoder.opponents:
            if game_state.data.agent_states[opponent].is_pacman:
                invaded = True

        shared.invasions.append(invaded)

        #only remember the last 16 and the last 12 cells
        del shared.invasions[:-16]
        self.loop_history.append(my_cell)
        del self.loop_history[:-12]

        # both teammates can be sent through a different entrance


        #scoring, enemies coming in or an enemy carrying food ends the plan
        #(then the network decides again, we dont want to leave our half open when they attack)
        #the plan also ends after 24 moves so it can never take over the whole game
        recent_invasions = 0
        for was_invaded in shared.invasions:
            if was_invaded:
                recent_invasions += 1

        danger = recent_invasions > 2
        for opponent in shared.encoder.opponents:
            opponent_state = game_state.data.agent_states[opponent]
            if opponent_state.is_pacman and opponent_state.num_carrying > 0:
                danger = True

        if changed or danger or score > 0 or self.loop_steps >= 24:
            self.loop_gate = None
            self.loop_food = None
            self.loop_steps = 0

        if self.loop_gate is None:
            history = self.loop_history

            #times we went back to the cell we were at 2 moves ago
            reversals = 0
            for t in range(2, len(history)):
                if history[t] == history[t - 2] and history[t] != history[t - 1]:
                    reversals += 1

            small_area = len(history) == 12 and len(set(history)) <= 4
            border_distance = int(maze.distance[my_cell, maze.border_cells[0]])
            for border_cell in maze.border_cells:
                if int(maze.distance[my_cell, border_cell]) < border_distance:
                    border_distance = int(maze.distance[my_cell, border_cell])

            near_border = border_distance <= 3

            #only in the second half (timeleft counts all 4 agents, 1200 total), tied or losing,
            #after 32 decisions without the score changing, close to the border and going back and forth
            if (score > 0 or danger or game_state.data.timeleft > 600 or
                    shared.quiet_decisions < 32 or not near_border or
                    (reversals < 7 and not small_area)):

                return action

            food = self.get_food(game_state).as_list()
            if not food:
                return action

            #the border cell closest to us
            nearest = maze.border_cells[0]
            for border_cell in maze.border_cells:
                if int(maze.distance[my_cell, border_cell]) < int(maze.distance[my_cell, nearest]):
                    nearest = border_cell

            # Every other entrance (at least 4 away from this one) that has a way across
            choices = []
            for gate in maze.border_cells:
                if int(maze.distance[gate, nearest]) < 4:
                    continue

                across = []
                for action_number in range(4):
                    next_cell = int(maze.neighbour[gate, action_number])
                    if next_cell >= 0 and not maze.own_side[next_cell]:
                        across.append(next_cell)

                if not across:
                    continue

                # how far the closest food is from the other side of this entrance
                reach = int(maze.distance[across[0], maze.cell_of(food[0])])
                for dot in food:
                    reach = min(reach, int(maze.distance[across[0], maze.cell_of(dot)]))

                choices.append((reach + int(maze.distance[my_cell, gate]), int(gate), across[0]))

            if not choices:
                return action

            # the best entrance, the lowest number wins a tie
            best_choice = choices[0]
            for choice in choices:
                if choice < best_choice:
                    best_choice = choice

            self.loop_gate = best_choice[1]

            #the food closest to that entrance
            self.loop_food = maze.cell_of(food[0])
            for dot in food:
                dot_cell = maze.cell_of(dot)
                if maze.distance[self.loop_gate, dot_cell] < maze.distance[self.loop_gate, self.loop_food]:
                    self.loop_food = dot_cell

            self.loop_steps = 0

        self.loop_steps += 1


        #if we are deep on the enemy half already give up the plan
        if not maze.own_side[my_cell] and maze.distance_home[my_cell] >= 3:
            self.loop_gate = None
            self.loop_food = None
            self.loop_steps = 0
            return action


        #Where to go: the entrance, then across it, then to the food
        if my_cell == self.loop_gate:
            target = self.loop_food
            for action_number in range(4):
                next_cell = int(maze.neighbour[my_cell, action_number])
                if next_cell >= 0 and not maze.own_side[next_cell]:
                    target = next_cell
                    break
        elif maze.own_side[my_cell]:
            target = self.loop_gate
        else:
            target = self.loop_food

        #moves that get us closer to the target
        #(we only choose the direction, between those moves the network still picks, and the escape check after this
        #can still say no if a ghost would catch us)
        closer_moves = []
        for action_number in range(4):
            next_cell = int(maze.neighbour[my_cell, action_number])
            if features.legal[action_number] and next_cell >= 0:
                if maze.distance[next_cell, target] < maze.distance[my_cell, target]:
                    closer_moves.append(action_number)

        if not closer_moves:
            return action

        #the one the network likes the most
        best = closer_moves[0]
        for action_number in closer_moves:
            if scores[action_number] > scores[best]:
                best = action_number

        return best


    #If the move lets a ghost we can see force a catch, change it for the safe move with the best score
    # it only removes bad moves, the network still chooses between the rest
    def escape_check(self, game_state, features, scores, action):
        shared = self.shared
        maze = shared.encoder.maze
        my_cell = maze.cell_of(game_state.data.agent_states[self.index].get_position())

        #Enemy ghosts we can see (not scared, or almost not scared anymore) that are on their own half
        ghost_cells = []
        for opponent in shared.encoder.opponents:
            opponent_state = game_state.data.agent_states[opponent]
            if opponent_state.is_pacman or opponent_state.scared_timer > 2:
                continue

            position = opponent_state.get_position()

            # We cant see it
            if position is None:
                continue

            ghost_cell = maze.cell_of(position)
            if not maze.own_side[ghost_cell]:
                ghost_cells.append(ghost_cell)

        #No dangerous ghost around: keep the network's move
        if not ghost_cells:
            return action

        #which of our moves let one of those ghosts force a catch
        unsafe = shared.escape.unsafe_moves(my_cell, features.legal, ghost_cells,
                                            enemy_capsule_cells(maze, game_state))

        # the network's move is fine
        if not unsafe[action]:
            return action

        #the other moves that are legal and safe
        safe_moves = []
        for other in range(NUM_ACTIONS):
            if features.legal[other] and not unsafe[other]:
                safe_moves.append(other)

        #every move loses anyway: keep the network's move
        if not safe_moves:
            return action

        #The safe move with the best score
        best = safe_moves[0]
        for other in safe_moves:
            if scores[other] > scores[best]:
                best = other

        return best


    # End of the game, nothing to do (we dont learn during the contest)
    def final(self, game_state):
        pass



# NETWORK WEIGHTS
#the sizes of the network (the PolicyNetwork reads these)
NETWORK_SETTINGS = {
    #one 3x3 convolution with 32 channels
    'conv': [32],
    #then 5 residual blocks (2 convolutions each)
    'res_blocks': 5,
    #then 2 hidden layers of 128 and 64 for each move, and 1 output (the score of the move)
    'actor_hidden': [128, 64],
}

#the trained weights
#.w: weights and .b: biases. load_network() turns them back into arrays when the game starts

NETWORK_WEIGHTS = {
    'conv0.w': ((32, 10, 3, 3), """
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
"""),
    'conv0.b': ((32,), """
EPTzu5p1oTy5lTQ8sgVEPRey+DzcfsI91o+vvOoqyj3kz7o95pKvvcKum7pqlh09QJEOvTOwUD3U/Dy9sMPUPOJV9DwcpJu9i1tU
PSux7bwlSP09XICMPRRljD14Mnw9iN7LPLyfPbxQgcS8+UDivexwDD2Y/5W8lnupuz9UiL0=
"""),
    'res0.0.w': ((32, 32, 3, 3), """
yxhcPUKPFb7Ajts9Tw3+PESdhb1U4Z891J4yvfAx2L1o/qk8sHf4vdBwT7wlcMa8ZI2UPD7jUL0W6GQ7n4AuPUauEr0/a4o80ps9
u7d6/b0GnJA6bXdAvXI2k71CNYi9L8IGPGEwT7wZyIs9rWC/vNHokL3mh5w9m2umvXANpju/2La9Uy3qvTMIwT0s2CS9DJSAPbD7
Vz20sYo8Mua9PGcQqL2qlrO8Ka3QPZCizD3xjzO82FC4vepWuDwosEG9CZ1qPSalarziYZA8aFRIvRZXez2LvAs9ajcJvTp9yTw5
sxo977LrOx2PcrxoHRA7JaH1vRNLpDyvI1O9vSyJvYYeCb0vv8G9NHEmvZ8diDyuY9U89DekOz8/fr3Oy0q8Ot54vTycZrufOIE7
faEivV7NtD0NaL4870oOOwbdmL0V4gm80YH6OzjBaT2rm3A8CLbMvUY1mr3Od8O9urfZvU7pw72w0YC9qTd8vVamDD1i5yI9Qnn+
vSwbUb1RIBG8eTkLPTYVJL3DKw09mU+hO5+SQbzhGrU9YSFQvTSsmD0L8cU9tL5XvUv2az16pBA+RTnNPPpIXj3U3J+8dYnKO1gv
JD33NRK88FLuPf+VQrzBNZs8g/wFvXYWA723jrk9bUZEPSopVrxBTHu9nlBMvZLpTb22Ey290kMZvFczXL18TS28A4MJOnXnXbw8
lLG8xA2MvaIelryWSPM6gbP7vGpUEr08+7i9PcOlvKkBqjwFqwS9QXGoPJJ/lT1wYhU8o+oePEaEwLv2Agu9QriFvETdCTsnm5a9
ogH9vRh5ob0Mk6K9IUROvTjurD0wCpm8JVzIvcmRtr06FOi6+Q6LPeV50DtrsJA8q76WvLCLNLzMLLW8GDR3vWddGDwiO569cQGx
u4sFAr3LgZC8ZjNKPewTT72dh3Q8cA9JPBRHN7xr4oW9xhygPBe9hr2uLJU8a9IDvYxaRL0PJJy9BaQHPDJZy7xupOO6gy93vUxl
Hj3n2d29MEisvSZns70Kqe28xK1KO1ksK736Mc+9kDXIPN35irzFOYo7mPGIPCgRPL0Sg1u9JM3TvV6tpTvbT6K9ILB0vcR9R71T
iSI8a6lDPTkP5z0yINi83v4xvDh4W7yNZ5g9iLLZPH+Z6Lx1YKw9NjlpPS5jZ7zpDam9EBSDvOJqvDzjxOm9uBjyuzirkT1k5UO9
npxPvWDzaL0uvvM8yJlsvVN9pDxqC4U9ZN8FPTn4zbxHEKS9q4EBvDawwT3FzYO9dPPRvL/4Ez2G/iu8Lh9MvQATkb02yXG9dw+Z
PBu5yj309v88bTO5vX4xAb7gHx09galbuxYGAb3AS209dFr/PP1+Bj0zLCq9g03TvXA0uL0J2aS8SlvKvLafob2IIxk9IOuavRFJ
77sRJ7W9WvEQvdwNdL0jDoy9SF7ovawDqr1VW4o650JSvX4Y1z0YSmI9soXBPXpOBzs50/g8iFsKvTfPZ7yo3MS9+35TvORnJj5O
OaK8hJo6vScPoj1NTZA9uA8BvWHSyLuGuEg9UPx/vTzIEr7o6xe+TdGhuz/6e77+mS889wwqvQPnub0Ugyu93VVRvHMB8DuOcdQ7
/ur0vBCI0z1dPcE82HpivUpJHD2cKIM9rSKaPLhqnj2673o8p0+sPYgWfD21h7C8K3XAveuM/r1e3Z67HPGAO8Sanz31/ZE9g5Z/
vFQqHb0mHwO9GuAkvYIxv70+zQq9lq6ePaZurj0QL5k93DLYvVCeoD0jgII8+RWOPYjHRj3adjU9wYzNvXVKKr4XYkM7zCGaPaJ/
ez00CTM9DkPsPdnyBL2iKyi91mW1PZ4+rD0JBBI6BrOCvorqATozr5K8eNqoPQ5wOz0Zzp69NnRkvToIIj1Ku+I8iqm7vZbZoTxz
rPu85nKYvXXgKb07dum8kP4Lvki1lb2XglC9dO6Eu3RlYb07soo8iX7lvRNUobzu5gE+fIURPsdN5TxGwYY9JBeAvcWWhL5hvGS9
LKVbvnw6trwsMYI8fhI6PSHveT2htao89PjYvGkh0D27nmY7p7S+PCtv6rxY8ga+7sB5u0yCVL3YZ8c87VKFvb8Qpju+Xju9Fn6h
PSM7E756Frs9DCMyPQLavzs/+au8XdI5PRYpr72YExI+lMu+vSaTF72BnFI9pD73PNpi1r2lxQ28GoqkvYsCEr7mo309p2WOvbH7
HL1SqmW9VDvxPXoYCr3gR1i9P4Q4uxYZiDsiBbk9nKtQvNjwOL1wO/+9JMeGPAOopj2EAoi802OKPaulrbz0q5898DPMPZ2QCD0i
vBK9KQNGvWmtfj1gyHI91POZPPCqhb5o8Ss9rMEGvjBR1L0bxEC+w3eovep7U73jkXc97mndvTiRGb16qJw8u0AXvb61OzjSgwG8
+d4UvdNF+Dx6Hb48DP9/PW39OzwwSYS9toqBPQVe5zxsyDs9OJwZvQHg3r0Ko4e7DExwPWNahr2kmwE93R9qPbCWh7zUHg49ffZg
PffZ3z24KT895iUePOqf3LtGBZk7tzSyPbbNQrw/Ing9QeTNPd28V70laDc9l36UvRoJ1DzSsLc7CX7NvIwfNL0HBdW8kOAAvmS+
ij0NSMY9v+OdPIfoir2ANDW9v9A4O9cbib2JRdk9tZXLPUPyOzzUOfk9TmoVPgeFfD3GeCW9m0nZPWLmxTxs5qg8hpwIPAQrkL3o
tua9gCvYump+5jzGTBW9pZZ3PalCOL28tWU9Ef3AvU/mX73uUac9lF5rvCfgHL0jvcW8npOtPRYooby1fAg9ZLlRvkozvj3WbKo8
WJLavbphg719IOS9zR/KPXX/Gz1czYa9P6MWvmqqaz0e1Xg9Nk7mPLyjdj2gK0q9tRX2PRJsOby6BZa96G2rvRoPtjsESzk9nZDT
vQGUor0ijoK9UdwKvvDHo72JZgS+uYMnPdbXQz3O9BG+0leVviZr0r3s5M49k4eVvaMxvbw39B+9dYepvBNQP70Inx67RdzzvGIR
lbyc4QG+b6gfPjVqxr2WQSc9mCfcPd1Kqb3IDsI9KijEPIhhKb6nMak9FzcbvrL3gT2e7RG+4sGjvhvMOz7szEA88HGPvd8afz0i
KE88deoVvqKbeT1zzgW+ThUBvls1d723tJ+9splXvQIsTb25ArO93ny0vTnH3r0MO0W+/5sjvshmIb59wDI7KpdAvvbmyr0HpBy7
zOmRvpJsQb7Bda+9p93uPeP9AT2WQUM+MHqzPXXLRbtbqyQ+GMjIPXJCAb4E/Pk85njQvGL3yTyl2X29F1YcvMzId73zvnE9CNVv
vcxJ5Tz6hUk8TyNWPGRixb3dOoW9C78dvsq9p73wNUe+2EQmvW5xLL4fLda7aO8xvagqm72+H0q8XWrcvXLaq73FR1U8Gh6ZvRwK
9L35kyc+UMq1PUnXvbytcBY+OpXFvQ7pt73y5ok97Lr3vUPF671VVHe9rFZUPbxpCb5BVSU9GQ5zPcwepjxgNsI9jdPXvasImr7M
6n87Jrsrvo9vsjzNwac9fylKvq7dh71oG6G+/aYfvpbVqL0m5TU9P1alPeivmb2MQCq+SEJSPYrmRD1OoBu99xtevTp7Dz1UjFC+
co33vQNchz0zPIu+mxCCvIQWS74QJZG++c3vvGoZdTt8p1u95C2jvZ6NLjynXly9NHx8vLaflr0XhZY7x6umvcl09DzP48A9W5sa
PEvqdLyImpg9epLNvekcWj44HAy+RxgNviwhjTxEYgS+iqaGvt01lb2I0929z65wvaReOj2mQT89jaOpvcZyvT2l90O9qQWGvWIL
4TzgHP+9flOXvRcAmr3Y7iu9Ubyxu0+/Z7vouuu8DJS+u+LnGrumQTq7z1uBPRl/Cj4F5X29/05ZPKbfib3uiYO8trYmPXzXzb2s
xck9dvUiPfaoUL5SiGU9KqsJvhxx8r1QFc09RDUzvnKZQ75uxMo9/hcvvu5LNLwsv9u8V0wUPeKKq71LpnQ9cjtYvUY7HD2mrcm8
rfeJvQ6uiz2If529a6Alvga9rj1GN3Y8mBDrvLzAsD2iamA9FE0Pvk4zMD3aUeQ9FO4Zvi64+TsD6Gk9GqbvPXQlLT1KO8A8eDlS
u9vCIb1rJ5A98DYxvuCqAT4IJ3w91gEVvnl4Kz2KlI89bDufO29SxzvDjq8959D1PesFED15rRi+PjgZPmOf0bzBr+u7ErwkvsW/
gr0lVZg98Y5NvukCl71m/ou9fBK5PYTg071FCCU91KfGPbMbZ77ARAI+Q7KJvQZIhb2ZvMc8GQa3vGDpxzyleo68wjKOvSquoz2I
Amy9qIg+vRMm3Dwo1Lg8HBH0PeLHALxwcgK9pC9Ku2bJeT0d/4A9tjh4PT4KAr1ED/k945JSOxq5oT00V6e8OdpbPPMtkj1NZ0c9
c2tZPZZDe7zfPXi+TQijvONeLL7zpXa84EWtvEPPCL6S9S6+kajSPZf4P76az9E9RON0PBU5jj7xsd68YQEPvpY7Gz3+GG684DcC
PiytgD7tgIg+JmqmPJJPqT0EbzA9D48MvRbgKLwNgKy9EMmgvET4M7xqWbc80X4APtefGD6szla+RaCjveJ3+r0ybNC9UMKLPfJL
VD7CmzI+wpISvkhBDb2s6v+9NKgSvQeQlb30RyO9LgScOxxBrj0hHN08dkKOvXdnRL2kkmq93FHuuQY6Hj776CA+EnhNvK/COz09
yS091m+qvJ4yjrwgxC49yM4BPieP573kdZ893coUvXShdL3wxwm9swvTvMH5z73wqMY903ehvaATEz0e6WU8z8NjPXwgn72MJfK8
qdEsvryMDb5kRva8FNXfvZQWFr48CmC9NtgIPURIKL0S2GO8Il/GPf6A+Tui0K49ulJBvVOsHr1BThS97CKTPYiJXrw6vfo8GLmh
vaqZgDyTvCO+Zd6QPe5fpr2jPh+9/Mt1PeDTqT0pmSi9aXzfOnCGAL4kwB+9ZEkCvozn/T24Tg47e9KfvRIMBL5KnGU9B5jWvCpO
v710H748oI/FO/qNlj0AhF08sYspPqvGgL1iqM09+mUnvWIejz33brW8q/ARPfoL0byAqhW9Qp7IPKSF9T0lDuA91s1QPETq7jzu
qh+9j9UOvcBMvz0vINK7/DN2Pecbgj17NvK9zpn0PW0dGLz1DIM8VLUJuDb5J714uze9oqECPgw8vj3+Dbs85J2Ku487kT2Ypg0+
O2mfvO/tAT7POK49oEv+vIhTvT1RFjI9PbC9vKhwNj20u5u78C0dvXnmxbtehSW9DCXuPHgZRD6O+pY9uF5XvREKKj2MxDK9i4O8
O3QEhz2xozQ8YQhWvR4Ksz31ls09ssa9O/WQFD2orU29pUwfveQnoTwwA5K9aM2OvU+72r3JUr07uuHWvU5I/rs2n0m9kUwUvcpR
Cz4Ob0C+GIciPc0/Lr35cZ69FrguPdTouz0uEvw8iLDmvcArqL3SN5u8x/cePTqanbwI5Qw+cnPVvWqBt72YghC+VHCDvPDEgL3P
IZG9EQx7PSJHm7zyBrC9g86vPEr7XL2nlY68LhYoPHoXLr0pi6O9fvshPhZ0wT0swHg9QXlDvUd9RLuI4wq+hnAzvQTXqL3G0Jg7
vAhEO9nvAb3WqQK+QqetPRqh3buSfiW8LLH3va4JpDpQ6J28oLvrvQuQF76gjry9S4FlvFh5rb3nYEG9yCedPO3+Oz2WHjW9LF3L
u1ZwAj4+GqK9xBaEOiZ7WL1uhYE8kEVfvZd7Cb6nicc7+i4TPQCcL708T8w84F8pPWuPxLwTrPQ9ZPd7vAWfxb161py9X7VzPRE5
az12TJk94Caauri0qD1NgZ6937Gnvehq5DxdyQC9/Dqjva+Alj03Iqc9WSqlvFZumr2gNxs94sqoPC1snL3DECM9IMPnPAv32zsm
vIM9eEsnvhhjgz2nOSm9YoUivB5ypzxIHYk4OlcGPZhAA7x5xg09y+s+vRJXdLwX9AW+FizivFzsfD0kobm8zhqfPC72hL0/Skm9
1fGFPZiL3z0kngK+HFCCvfGZ4Dys4TS9r5u3vI9FGz1SYGK8Kl2pPAYCPrzzQRe9VmJhveKmTz0oFYy8t6STu/67xj2sGtw8Sfs6
vEZT0b0HC4o8y+F2PWfZPD5Ep7083pmhvbZe1z0UlVE9YA3rvGPuDzxBEEs9QAwgvvzbg73t4i499KgPvkY3mr1xkOg9LUsoPehN
Bjyy2KA8wmx3vejuvD1uwgI6A7jOvNSulr3AJQy9hbduO4edoj3z56E93Rd0uuVrjrx88Y87XEAfvnhZD76sr129f42Dvr7sTj0w
jey8jjw8PkBJxr0H7Ms9tE4gOWdqU76WKvk9Aa0+PGIOfj1gCDY+pa2wPHPw/jxsmDc+y80hPl8GXT10Rw29nEkBPckz7b0Oz0S9
MXyzvNJbyzxb5/C70o7dvEnzOL007LA9MtqQOz6NjzuNkqg9xHi0PVLwnr3AJ5o7Xo1SvXYqKr291EW+wU0ePW61WL3xaGy9tcul
vfQMVL05RKK9tKgcvuGA0rwJN4g8vL+tvS4xkr1sK+C8gIlevamdjL3E3Na9sELHPQa8Br6qX0C9DXfuPed/P71DEei9JpTqPDXw
sL32jmq9JNfoPUaairzoc0O9kAwrvPS+wD3jmJs8uTyZvZAlYD2SRUe7v/wtvrTwQDzeCwa+DyKYO1Bhsj27Opm7TWVVvVSb0LzL
AbY8Xp6dOjQuyjt1ahu9gtAjvH4jgD1qy749hd19Oxu3jzz9cIq8VOv7POgx3z1Sf+G82u+MPDlWzzzZfJS9lwFavEBhyDu8V7E9
GPptvT7Ifz2uPew8JiAFvTLSJryzvOC92toYPnVGPjwO1us7O+kBu/QkVT2cpcO8heBovRuM2zw8byE9y3Iovc8ISjwomEm9cV6c
PIHq5zyrqR68aIqqPImPyD3J/vC956iqvZv4pDxz4dq9wPi9vM8SET0xgFM85/XiPdqdTjy+ubM9D7P+PNfitj1vAF+8HrvHvfXx
ubv+b3o8TrCrPXmsET1wNK+8xgCsPR5qbj0QBUY8o7f6PRHF/DzHNlS9Zemevf2inL36Ypy8mKMOO0zyDD3VcBa9CByVPVyT5zwg
p589Ct6luzQi1LwgwXO9K0KfvCSu3bwb7jK9QKqKvPoIkbz7/7G7jnufuz99Xb3Jsm09FH3zPbsyq7t8rEE8RRfVPEuA3L3Zus29
e5iUOzwEsT1HxjC8g3ENPD2voL2ukBi9ZGWOPX5Qbr1s3Ss8k33PPDdkj71c04i9q44YvqFSUb27Whi+c66dvdRlpz01S1q8RwLd
vVlwbD0kQzW+HXwSvKQDnLyPTH099T54u3i9Mb7i93O9ttbVvCj527yQqAY9AFwIPBYPWj0+uyC8RQwKvT0yKb3OET4+gGEnvTpy
2rz3gGw9nbeivQPg/b3ia408tAkQPrLBpr1+Jyk9eRprPf/rhz66lRi+NEhdvSX/ibwgaYe9hcmaPWXIIj4oNYc8hZRhPd3/njy6
ope8NmsmvbbC5737wEc96fqMPYIynb1CKdM8BLEgPulBx7uXix2+0u9QPYpOFD321eI9bsugPUQET70/tQK+CHFYO2skUDz8chU9
DxBPvRkkCL10dGu9B55APShNaj2WRF497y+SvERrf73xdGe9Ld4bPjg03bwINX+9lrDBu0FSjTwDTsQ87zoAvg4kpzxRXgg+qzBo
PSZnZT0J0Vo9zNURvYWlPL2UAAo9tlKUPWmE/T3uZ1s9mFcPPnXX6TwKSgs9RZlfPVZNjr3BEBG9dEmIvah8RD2Ad6k9lFr8vYHc
HL3OEBe+5hI6vcIP8Dxp/I88fQ5kPMRH7T027Q++znIUPYK4L70DTZA9sOGZPUDXWD3IBRk9gmxhPXQnBj1Dm9e8O2uzvBnSFrwe
pAA7E3lXva9dB72+04W8uihgvV3ZjrzQMQK9vaqXvXBjgLrBnGw7aFSGvNLu5TymUGg9MIIBvuKlwb0Qiw893CrbvWnR6zyRcJQ9
i2vzO9alBLooYNE8RB0BPfImij01ABY+csrDvEpgEjwucBK9rhVuvY+fKz0WLxG+wEeIPQ6GoLs67TW8y6lKPT8Qu7w9u9w9oCFZ
PZDocT32j/+8C5Y2vdTBDT2yhys93C8ZPYD3pT3i9uW8373xPOs+gj284bM902VhvEaAxLsZxT49Kz0/vL6G3716eGe9TRkSvDfi
Lb06BiG8ctWMPTSFnz2c/ws9HGeXPbApvj3lGug7H4P3PEAibr2SKfI8sk7CPafA8j1vnjM9g6KMu+1DRT0WR0A9Q2V9vFAYSr3E
49U8lZvePX4zmz0xypU9KpN9PbYFCjwKORk+ZBdjPThv1zzyuKQ97wuSPEy5ZjxyQIE9XqhivPpTP72KQR49s7CkvIUejT0mRDU9
Di+0vTkTBDxpYtu9TVPpvTciE75x3jc7UB8GvekRaL1T6q07mrHXvWBEwL1+z7Q9LtT8vcpV5r1cuoW9ocjovXv4pb2aDgK9LRMD
vUzm7jyuBz29nl4zvUIfTj3MpfI9PvwZPHNQmbwCCok8Py0SvGMrdL3sBZy9ds/dOiRQBbybqPU87uVmvJVTmbwCF6U8SchgPRkb
uryRlkA9lOSTPPpN2TwrGdC88n8/PXXj67zGJ9y8lrlBvmCTlb0K17e9WVACvoRoRL3Ol0++n/+yvQ5p7L0bCgO+N4r/vexypzqB
Y4G9PFIxvr7sFj3EgMm9AnDQvbjLub2+aOC99yPTPbkCYT0C5TI9RFLtPPHBVTuT8l88OQEMvSTYaz3u2pI7y5q7u5s0kr2/JmA9
VO6HPX4air339Ha9JsAHveLvfztOhRi8Sl5kvSvGhr2dxGu8cf9rvPBkqT3slgi9Sn2UPHJCkbzFooG9BIYivZKXtT3t/gS+23zY
uxrqpL1VswO+gR5svUwuB71qpSY9OhSfvb79OTyTS8K801h4PPG8sTw2Ea68Z6XAvBlZpzxFFX+8omi6Pc8jIjyIWgu9eIU3PEVL
Xb3Erbo8mLJ4vAn+AboysOG81LfQPeLPhL2zYuq9ou1kPXqkAD3EfKU7o0gFPSaojjzAjka8SanLvY+QoruEGsg7rU1HvQujZb7m
GfI8kBVLvQ49Pj3/BfO9IJ/NvTowuT0cDtI90lutO5oUgz0Po/o9wBRGvSSflT2zbNU9zdnWvUaKbjryGXy95ISCvW1KlzwGRYW8
WgAvvcICwb2JdxM8vt/vva2pKzz0XpY9iUMgvedhaD16NIU9o1D+POIL9Lxl9gg+fUJDvjb57LwhWiC9vr0vvrV1hL2sePG849iW
vXKgwr1EPxG98iPtPObfuT0UzNy9fJ1XPeZgiL0MC0K9cN7EvfCIgbzmDBa9kWAZvsdvxb0ky8u9Ug3MvSgQgb3weRU+SEYuvCKZ
Y73Gy1C8FnMDPsuojT3VhfI982AdPWQaNTwsOZq8HNj2vdTzwb1MLwy+6AGfPXRrq734aOA9Hv1LvIJxij0iruK85AmQPThK7bjb
DA49LjAPPOWhnbtwuL89Q2IyvSQxVDyFlb+8XSyJPUaJmLxbfPE9aDVbPYXdN71SsIE8nCFoPOZDLL6z1Kg8rTDvPS1BqL3IY388
jBirPZDN9b1akQg8nIWlPEtVgj2Up2W9IW6mvBJ9CLwbw5G8wNGKPJY+/z0AhCo99qw3PrqIKD6tg7k9ZE2lPRjIBj43jPA8IHQH
vbeV8jy8yaa8/+rlvYtM6jz3HlA96OqFvCri6LyOWTK9y1a8vXYyIj3mMYg9MryGPRfLJDwsGpG8vAFIvVit6b3bLbu9jrnIPRhI
zD2O6xK8QcnRPKKqRbwPMhi8jnNAvUDcDb6EasS9KqCfvTI+nj14C6K9w/EEvnfLC712/289HcUKvlgC+DsBwGO+RGmCPJ/g9j1X
z+a8ehC9PTPBFzw81Dy9KGEoPZLsqT1SNeQ7caqOPHwxxTx9twE9E+RMPSytQDyASnY9veTiO5KkFj1tZvU7VPIJvuok9D1guaG8
RaPFu3ICMjwU7CG9mX39vQJRybuDos+9+mX2vKW5yLwc8iO9R8zvPBwZoD1tkow9dqgVPXuP+z25Wwi8bxmtPXWLVLxRS329Ra6H
vVC5M7yhWJW9ZXlSPe1xwbyzBcm9kAjwvE7OMj12QmC9ielzPfPhATynJra9aFyBPWGmwDz1ICC8AHzEvMh2qjyyxRK6SW5ZvXAA
Gb0vXxQ9wFoOPY9kC7yBniC9/CTJvVnXlb1+hgy+iHYdvdyyHL65DYW98x8PvWaT2b3nNQG+aT2UPWZzDD0e+lu9nhaQvUG+bz12
gsk8SrRZPKxBnT2NTvY9Xx6mvIFh270VJS69IrCnPHrwTz1w4j08V/KhvHfgJLwdkvG9AJsqPOJgPz0RR988w9+EPDifdjnMeY09
lEZpPbbror2AzjK9PvsfvQ2RbL0zccO60GYkPdgn6zyc6AY9vOWWPHadOz2vLHg9WfcFPopjRD3QvJ89oj29vRxMmbyoZPW8Klc5
vCz5ubwnipC8WQhxPExSOT68e749d6YEvQWwzryo1rq8ghWJPeEJp7w2JPQ91IAdvMXCUryZham8NNaSPTrryD09q8u8VOS2vSiX
Rb7RwhO++ZPtvBdBIDveElC9ly8VvrxBGbx0fKm8U06UPUDYbD0cMtO9wWbQvHArs73ERL29+vPpvUR+RL7pou29110vvRnMRL5I
bCy9D0WTvWeA0T0TkAK+UB9YPdBB+DxkhM+9gKGSPY/SeT36YAa9gFizPU492T2Q2ag8LKQDvifklLxuN/O9r4vDPF6LIz0W0Iu6
eSqbvbObc70n7Yc9cqLMvbgYpL2A4Io9LIhzvAPCTb3v+Oc8RnUQPn2uVr1zHYK9aFIovapovLwh12U8ZrCGvRBFLb0U7cm9hdXG
vTiT47zaQpw98LLtPZY3fj2FUsE8akkLvbIO4ryRB3+94lF6vEf0urwCkry9AHTuvYy7O7x1CKk9ZGbTPK1T1rxHJSU+M8JsvbY/
qDy6HSO9GXfrvdvEpD34LAW+1CqSPF/Wjb3V7c+7okixvEHpIz26d9M9QvA6vvT4OT3IDzY9zPq0PB7Cyr1TERI+ctPJvYjp+j1n
6xq9LHGnPB2xn72jfYA8Rw8evkDGPTvlv469T7HrPc8ACb0O03m9ulclPXl6KL6OPeW7kqndvT6Uub21GJq90/Y/PlWPoT2ytBE+
2I6/OpzcZj1T5wQ+POIGPSC5s7zsbEo9ipDPPCkSHrwi91U9m8UOPC4DQr2DPGC98+7dvQNLz70nWBK9BO6SuxJ/Dz7KeJu9qQMh
PZA0AL01HMs7HSKKPaKpTLx/4gI86GuMvcv8Fb4t7qO99CSHPIWsMb6m5Cy+KZjiPDcwIL3mExW9llegvb72W71ZOsY7r8qcvapD
ID1gaB6+6j8/PbLWX702aXC9/ENlPeYZ/DuQP6y96T8YPQAXRD0EQpI9jGcaPS8Pw7uhtsW7/H0vvQ4Ij7yvF0y9YOeWO40d0bzF
YLi8jLrmvQeW2jwKfwQ9iQsRPNNKPbzM4d+9KyiPvSV30jw2uAa+EODaPQXygDwMX8+6JL5dPcdFzT2he7k8DFu9PWayED1syjm8
SoCkPXkzVDtUc6o7xmo5vHvuIr5glwA9SLgBPI+UVD2+p1s9fLgPvXdwir18Ay49wNSJvIRI8L3yKiY7vzHRvLmqFb4Wkhe9hOz0
vLdhb71d7aE7vuk+PARlkT0ZuJA9pI8wvfqpNjwBpAq8Iy96PTAIkL2EhZY9H+3FvLMNxz3NN3E7ZBwsvQevrb19ngg8UQgDvRLe
C71855K9tEQWPi4dC701ndQ8X7JsPUiyfT3fdhY9q4LOPHw88z1OwTc97P4JvXq7KzwywV292hKTPaWifz1DpAu9k03ju28jzTqM
RV49rJpevaLMr73f9is9LCJ5vV0D9Lt54Kg9yPw+vYPJkb08voQ9psD2PPhHtLynQJ88V9N+PaWZnr1JW7e7UNQJO+3mkz0N28u8
88KEvI8/IT3S2bC9+IWevYGG1Lxvrbs9VU5Kved0Rr2Cpnk8zGukvbOp/z0f6i89dZgsPbk9Pb0ujY29LiCQvUw7K70Mz0c9vO9o
vXGxTD34rDg9/MlwvUaWZT2YCFq9TRz7PcvhCr1lNYQ91iltPeQfzLxKthA+zT82Pii0qTwHCs49xeS6vdLuVTyKelA80zO4vYo1
hr1FFQu9TbRmPOsQvTw/uyc9osj5vETXR72wiR89Px8fvtwThj0PB429WhqevTqUCT3ltsa8QOqqPXYo8r0AlWU8ovEOvao0OL1c
tC0944sxPnCdzbwC42q9obokPWrP371JDeu9KGaAvRpurTzFKsq8XuKZvD7jhzxJlXk6fWiDvKA5iDvL3B48FHQovaxZzj1rWNo8
fIrrPcUg2D0LAwA8PKuvPRfSAz1k1Cc9OeXxPWZlkj16Tc69Fj+PvXtRKL5C2em9gFSIPassiz3mQSY9WRhivcIvZ70Px8K9bnRD
PDATs73G2lS9RR1iPWhTbD1SADa99bHqPBbWAj1e+1M99uqKveGAsL1P+CU90h8NPXp3Sb3OYIE9HV0PvNzAY704iei96P63PKqa
cD0296+9AdrIvWiqqz2aL7C9So9sPEo0TL3rfpc90SfAvbF3Fr1lG7G5HsAtvt7Zgj0mNKq9qy6rPXnqfr1zVsE9TCwCPELUIT2H
q2M9MqyfPUeqhDwgrxG+5D35vM7HIzzoU3e6ymPUPVvZQj3GDoK8cEfSvSy5szwmGYc99lkQPc5rHb0YcAS8g6ebPSjdFrylcTG8
hAD4vXZ4QTz/B5W9jNZAvYZpu724E148Jv0TvYC6e7yK0t29ZZ99PVmQ0j0hSO88l3GtvMKDXL1g8dG9HrCTvUG8tr1OCJ2962dI
uzvDgD00ZKy6pPqGvRhCID1JXJi98oAAvnJa+rwUeQe+yB5/vbPgJboHFre86bTSvbIcFb1gTL29EAWXPY1sejvVTse8wge9vWYO
Pr0C/jI9XCaRPeS3Hjzoc5Y9xOYRu9v5bTtMRh29wiUmPWs3Ar21k1o9/CemPHLtnD0gbtc9mWH2PeNnJj58gFY9fOiJvFMNjr3u
Ys69GAQZPfeab7w2iq89WFTfvb7WSrvC/BU9ehySvf6NiD1LuMu8Vh7ZO+Gixb2UMxa8r7mkvDIIwb0tpyY8SDdxvANmnru1LRE9
txpgPSSjX73MJVm9MNaivPUZE7sYIOo8WyrKvXQ2TbxOvHO9q51QPa38zDzj87O72LsePKosOz0geNa8ste5vPjaLj0BkqS8CZWT
PYSfnTyvPxS9FVCzPQs+Dz715qg9wq0yPS4QzD1jTvG8Jo1ZPCaYojy7YCS+iEp5vMZMAL6nVLa8vc3iPF5mmDxZWse9RIVTvO6q
1r25YUG+PqK+vaEi4Tz8PYw8R95NPZd6vz1xp9u9mvOzu2XMBL54lBE+LrD4PB0WJzwf0q+9ETElvoEQU73hqgq+XRmgvDOYAD6N
/5c89fVEPY61mr1Wcaq8L4BiuwS/Cr4+bS69gnhkPW3oU70GN8y89N52u/yHXT3yUqq9hBytPNXMMb7UGay9EdPPPZgOXj1OWS+8
GkK5vX8OUj3p56i7pZJcvWz5szsIYr87Qx0Uu9gMIT18vkk9+mfwPIq2Qb1s7Mo9/ve2vbgrfL3deG69JhykPZyhCz6tR1u9GvQ2
vTs9Lr2tcgI89GKUPSTfkT02Mri8hPbPvKc4wrwm4gI9qyHku2wxB74RWJW9b66Ovd4Cmr0nZxu+APLrPUT6ED22YBM9ZjFoPSIz
urtyIy29X5z3vFN95T1wlsS9V+1ovrR63T1ucCG+X2GMvKvG7D1OwhG+4PsUvoqeLT6xVdC96mnOvWyA3b28DHW9RvbBu8ySvL3e
c5y8EolMPXRNsjxsFgc+i5A1u1glSr7sO548XzCgvcgszzwXqz09YsunPIY6R70fUOQ7euT9PG9uKzyUAdc80AgKveCIgj05rLm9
athNPYmkDrz5Qyi+KA8xvdnKMD0+DQM96Rw7vaJakzyohgo880sXPT/gX708wJi+DQCzvZoVYz10CSu+x5uXvMBijL0PDQI7V77a
PBCZIj19aMQ8LA0AvkIkxz1lZk2+4N5mu5pr+Ty4uSO+vULgPKuNWj2Q05Y8iUUCvZyLNL12VVw9sJzQvT7/8T0I7Q4+/loIPfwH
Pb40Q0A+gqMcPVwYP72AndQ9F+vtPQmGBL09wG09f6iIPVsUC76wvKY9rtaQPey1aL0UfQe+Tk/ovFBNf71cM5W962/aPbWsED06
GxM9n6/wPWoguL2DUJG91Yx0vYRRKz3SdsS8TDDYvZDXGLw7Z9+9Qe8SvUQQfbwKoPC9GolRPE/abTwkMvI92VkXvGsfdb2Zx2W+
spJZPRcjmj33zec9SAuVu8bSfD3SF0M9fLjjvTKSFr6ITgO+ISmDPFUcTrycky2+UFkQPhiiDb4gEKo8pkkCPrlbwD0lbRI9SR76
PZvUej248AO+FA97veMSITvfYzw9NVAGvYvckr3gVBi+bbahvEW99TyOlp69ldcNPe8WQr1kceu9oCCcPYvhFDsJ+ZY9njhZvqvO
nL3qMxy+VuqIvedYib1HzYu8IQiwvOJRCb7SHSA88SPlPfX8zb3Kq+O9Mo8VvZs0HLws/Ya8BM+WPUPYHrzsOdi9CpoLPmCzBr7+
Qi29r2RgPTuz5LzZd449Qp9bPcnSPjxu1wq+tfLmvQumkL1/+ua9IDcUvcZdwTwc6A2+tmzUPd/AHT1EARS9i6HBvfrzxjzISlu4
74xZvQ2SBLz0yUM9tZxSPWLtqjzpwhS9851xPNjNeb6g2Zo8VLbMPWt9QL0vb4E8vou4OzZAM75aAfW9wVU2PIudWb3tWmC86Xwp
vJJLGb1etBe9HAtBvfBOFT3x4AW9BhnKvVtPm72zWLs9LbgpvLyzGr0+hUk8N/kTPE5eKr5+XxA+UU7XPB2pLr7BGgM97y74PUpq
zb0Wamg9pDzUPbtMD75gaU88HP4FvWfyHjx8Y6M6sNUSve6D2b38eM48d719PRrpsLwNUsI9xNivPXT4O7uW/7M9zMsyPZSv771k
MHc9VAXyPJO3yL1I0mQ9oZwBPgiFmr0UgMQ9YTJXvhLYgbwO9KO9L3mkvFQc0T0Lecs8fB5Zvo0zOL0PF9S9iHicvbE0/L32TpG7
YfY9PY/a0TwHGz09jMnkvfwQTL0M7eg7TbU2vbirxzpagV09f0JcPfEEGb75rso6NuRxvVPZw72rZF69JzlMvXrRDz0odS6+JNwQ
PeLI072IerO9Pic4vhuFFL034TK+bSfSPcZ7sjzS526+vTYVvbQtHz1YoQC+OmoNvnhcZz1PEpC8npiuvcg+Lb0H9M89qlhjPQxG
Uj1z8pY9+mr/vGHtH7waSEa+oqfQPEj84TyIGLa9v4IivLSUtb3R+Q+87vOKvR4DGT2e0rq9BiIpveq3jb2Sl7u8rk5dukLprj0m
5U49fFaFvQTw/Tu/IJE8PnrQPIcxlb1b/k27HSibPTEZoTy9+Ee9PvhlPHMbob2KQHo8/ngMvXZJub2NVKG+NUUmvQzkKD5wyZY9
UHaXPc6HgT0KriW+epQZvLB+x71Tkly9Y64NvEG3WbyY9e+9ha6lPE0Vxz1i6ps9v8OpPBSEiDwidKy9Q9LivJ4o8rym9pC9b9ES
PfXXGT0P4pQ9I6wKPWhTFTxJEik9rq0ePSUHNL2spEs8bxqOvQ7sfT3YKzQ8kLnPvadSLL6uBkc7tynlPSa3cb7X6Ik7GYRZPfeR
rr3/9Qq+13rhvf6PBb0IEck2tzw0Pja8Cj4GfKY9t7aFvJIQhT24gac8E7AAPHafkT0gqlq9I5mYvf71FL23yDM9RCsKPTSblDxW
Tws+T51nvWr+nL04gb880R1bPay0CTyjZHC86BhMvTgPzby+vSs7Y62HvvI9Db66aBG+F7KXvMCUIL21nRq9uF24PKJrt728yTe9
Fs6Xvdh0Xj2swzG9wuwFvsqYj73810C9vJkyvJOOmD0UTwm+WG3zvZ4q1T1Ensa9/AszPL12hT3b0oy9FP0DvLCBQz3mCCm9lO9C
PTzpQj0ZOpS9Pt+7vFqYzLzUe8G9fA2/vXJ+Ej0KyB++Km6xu3kwTzyLI5+9d+L+PbxJsT27Hxa95Nw6vcGcbTzeQl29tnMRPrSi
abw6vB8+RHX/vdoZwLoqvXQ9xf7KvWb+Gb1B64o9snrIuq39n7wudAS9SAJAPaJ0KrxvLDA9vGNBPQdmwr0PAGc9e1zOO1xC4jzk
7M09OMGBOp9qubsDdpe8HvWYPSZCpr3Ersw9VxO3PGIhR709gtM7bk5SPG70Nb0BQgS+rOsVvSenEb3pgoO92UkNPaTlkjwZ3Ae+
MHMqvenKOz1utq29fooBvpaCszxiAOg7WSOYO7047zxCINs8G1dWvaCYSb0AQ3I8LmnwvZQoJzvkhE49eo8ivlArn7zaHjC9aRLy
vGaTiLtUCuw8Kk0TvqXmaD0LRKO94fSAPZA5jjom+T4+aXLpvfgUqr4YIRe+wjd6vbqmDL0iFmo9VQWxvJ20gr3zkAC8JXGKvUry
FT3SbiI68+pivPmw4b26vaQ8b7xYvRefp7w+ggm+R+shvc+ZDD29k4G850nnPVjGXz6Sha089u0KvpCYgL06/h+9UtmHvNXWkT10
kbE9VU9cveSWuzxsAPO8klqQPRUHhD2esNE8TBB8PX2KrD1i6mg9rGq3O1tSOr2WV4I8ACz5PVqOpz0suPw94h0DPdLFCL6KNLK9
JEG7PYJHwLtMG1u91wtBO2QVxD35Jkg9wQ2HvttzSbvKDh++nKcVvky5qr38Hri9qoW5vWRHsDpgfom+17nnu4FQrLpbisW92yy5
vEq6lzxCNjG9y09TvdmeCb1OIpu9XWEePVPRnzxxIa09KLJUvDIS8bwm+Y28XqMTvXw/RTplZBa861PnvAZ0uz2M/VM9iRRYvU4f
zDt+4xa9U5KtPVb88Ty498M9PvwnPJeTZ7129Qs9p9sKvBN/gr3B5No8ZDfFu9RZnDzPwow8IsYdPUYxSzyXq7w9yqEWvZ2qkj3f
zqW8dH/DvQBJTr3hI6+91X/HvMhnerx2hgs98myrvBzNtb03OCu9KQJWPFmWMzzPZoe9Sa9jvTI3eLxe0XG9+g2NvZVyqr1Wbjy9
aehwvbV/ZLwUzDA8ljS8PczpOr1uUy09przIvWR4vbyQnuq5HLWpPGLXCz13N1+8MDCKvYThn71uxAK9Mc2CvWVHdb1lnOQ8Jxoz
vNU3uzz0so29JUnRO+a3lz3bci29WVAcvXxbK71BbC+9YizdOlaFQ72Je+K8JHiIvSigs7w03Z29gK/cPPE4iLwM/6W9rcyRvKRC
9bzHXr68YPUqvavRm7w+Bkm9I4owvTKeE72STzo9ZCM8vWa/hT0geqG8FY/yPHiMkrwPHEg9gj7OPE1uW7yyyrY8LB/TvGKXgz3X
WX09yUHwuw9clz2Kgbu8UDV8vXAJLj1jjL06QqSHPZW8WzyEWLC9Vw2oPUG+0D3ly489gAGEvGd1wL09q/K6/lntvEfxmr3LJ548
ElVavepFnb20jwC9jkSAvWA/qL0CoRa9nREIveL9xjzSB1W7tDwDPZd3qLxB/Sm8CY59vOuDnLyB+Iq9EOaavDZ36byb7VG96EdD
vOKSM7wdLJe9uaUwO7YZX734bjm6UGiOu+tvvDxo5l+9UYeNvcjzjDx+spi9/E9UPRX8Ij2Tgrs8uNU+vcZzxbxeLWe8OSOavaaC
ezzGWM27QaFpvPoPFD3JhOy84Z6AvbkiVL1cFpS9KUWfvcCcLr1Vr4M8xWDHPI5FkL2upoC901I4PAn9Rb2daAK9oOBvPJvVHz1F
tFM8mtngvG2wM70UEQ29ktqCPNeyrr2o05e9Wpj2OwJ2vr2ridK8/RKPPFGGYj3VNZY8NuzivLuxozx8Nsc8BUvEvDC8IL22qp47
hllYvaCliT3cQti8qjYLvVafi73ukBu9iN1FPU7OUz3UglU66h3AOoF6mr220jE9nv8FvRXdQD1ZLiG8nqqCvXjCLj2KV5u9BeWN
vJxlvrzeldm7UkAVvcaP9TzANgS9TWxDvBos77qo9ss8jzj5PE+Gor2WJtq8aMnOvRgRyL2KJ9u9/qjgvN6BWT0Zj4i9r17SPPYR
MrroWxk96RgFvAdssjxZ6z48f5hxvaqlbr2oH3C9U1+ju3hGlD1xh0E8g5mmvL6O0Dt91V29BHbgPIKp1r3ohwO+bGOqvP7YOz3E
tsw7gmrFvOUDOT2qwaw81PWevVFhRj2uKjM9szQ2veexDz36OiC7blAevUxGw7xgMk670uGiPVn8GT0H80I9lnynvQw46z3OZ149
pBLCPM5Myr0x7m+9/xeLPSCDyT1WF0882QdjPTW4yLuQJUk9rfCFPJJWfz3rbJm9ebMtPWJUgD1UALa9QLg2vY55LbvaVoc8NtyW
vQlpm72Zn9c8kH/fPbxspb3K2tS8hxtBPZiHtT1hLlw8rp/JPSIbPDyA29s7tJx6vbDGCjtSQ8+9w2m5vaX30jyyOQO9tYGqvTHw
6LpLKek9j/GZvWNHxjstpNG9yjFFvQbZhz0bjtA9krLIPRgQxD1EYIu9c2VsPXBkML71jVu7DHWsPSoJU736I529ta5FvWbNDTx/
sbQ89gpAvTH80Lx9bp48121SvJtDVr33oh48PSAdvV91AT0828A94n1tPT8D/zoMOHU9ggYLPewEdj3e07I9iQ2PvQIopTxEap27
f6SWOv78wL0dlr09IW5EvQt6rj0LVcU9uBIPPMR8HLwsW5g9c69MvCIAPjzeqcy9sJSmPWRylD3qxoC8LgshPUpxVz02jf093E2T
PFRwwD2LeJi63C6VPSqqSLqOZkA9fw9avLi2RbsSwRG9M5YxvFgcjTy0eEc9prhhvc6Li70XJf68qz4RvoYg6j3jrnw8/6LSvdqN
XrzuiLq9Jn6BvaMNqL3KZgu94JDOvTA7yb0sYSy9AkCSvYVCHr2YoY87UbfbPBQmO71a0gK+CPl8vcVBrr0d1J48FuB5vXbQCr72
d7A9N1RoPSxpqrwmUdi9+GmIvBowBb2SB8O84l0VPK62Kb17/Wg95YaxvfJHhT2eLxI8Kh9YPOgBb7zbOFq9OWwbvVD+fr0JmU09
MjgZvqj9aT3Mt0Y8liSLvdIN5r1qCc49s/+ovdEcKL4dSJc8QPaCPaR9z7h7glw8PKRLPVlcoT2yfF09yc39PZRAMz3erwU95Ktl
uyHoQrxX/Yk9MWlavSq01b0zwCu8QnKYu0xAGT07r3q8RtI6PhtRoT19vUA8ajYLPLX/ibzh3t29NCmRuxCvybq4pdK9wWwkvesv
Wz0egy69j13TvR04xL3eAcu7sYWgPb/7lrx33Y69inm3vK8537zdMPK8AFhwvbWqmr1jC5S9dXXXveydC74waXG9naU2PXhfhrwy
Xwq9NZH6Pa52mz1eOU49zbKDPdHaCj3PHg68lTaivXnZpDwkZyG9F04nO8gh9jvwHIG8YO/EvOKog71eRse8NZTzOnToLb0MXlY9
Y9fOu3Q+Ez1Zsg48WycWPthcWb1cbQa+DMlYPcA+fTyRGX28iVgnPcfMtr3krYs9fs0pvU+jFTwhI2q9SFpevfKeGbyyK5y8aaFx
PCAPML3219q8NJCOvaZFczxy0wm9a9LtPQA+K7wdbwm9OEVFPsSqBL5aYs48irgVPZ5HqjxJJdu9nq8CvZ5Bwz2u74S9aTcbvXFM
Db0Bfng9H5nxPK9N07w2JbY9jMU2vsjlKr3G4SQ92rsZPUL5FLvjoGa9mxz1PD85ED1eXCS9bLNqPdOf6j2F/Xy96UMLPY4k2r1/
Uqy9thCIPU+pK70cR648PJjBvJo0rL1Bf3C84cK3O5ClsD1WFgW9gwgaPLeoTrpGfRU9DAnBvZwerb2+vjQ9XqSxuwXuJL0gApS9
90iiPLPbAL0kQam98jLNvOVtnT0ibH29l0vWvZzcWDwvpwq8ZBpUvC4ctL0RTxe+7SP0PBO2XD0C+7E9gbmTPT0trTzod/I9mRnl
vH4CfzssZ6E9rjimvTjd6L1KYfs9+V4APsKukLxysxC+ifbCvS+hLL7zt1g9+N10PVlYA75z9Jm7iAT0PAB/xDyhCQO9a+y/vXgh
k72di3O+bE+8u+aKuzzJRsK913YrPZUvxjwVej88/PwQvRKAmD1dKAg8ZjEjPMg4mj3OO1e+GBwgPOLIiz3rq4C9jkGxvZ0mN76M
Ebu9Tsb2u69zjb1sLr48NJB3Pa60GT1+QC89YEOlvN4iFT5ENLc9hPu/vNj3xDjQpy++oMfJvXx+oz0MgG6+cjqnvOsdHD0cz7Q9
GuG/PUQUhz1e5sQ9bXeqvQGQxT29dBu+3u5GvaVmDb3uOEW9ydKpPQL5xbsi2XY9S+mJPZIpB7yFgF+9v6Y5vEr0mr24uKQ8QK8Y
PZCJBT4uRK29zB74PWYNH71gJRA+myMOPr80sz1GFsM9+Qu+PcDHzD2dlDA83reuPcRkQT1wBMm7lCeKvQC4lD2KLou9GnjQPNck
zjsV2oG9csCvvRwubz37r5C9eJPnvd4pF700AjS8sRadPD1LwLxy6GA9VukfPYvRhr3dzx6+ziaMuzj0EDzsw9G9RJgjPbDGB72a
6Hw9nVH/PHjwpbzw+uc8aS1CPK51Fz06iEm9EtGcPSwcYbzTF/s8nVAFPTSNzb0qYbu9MHlDvY1N/jzUTSu+874pvbl5n73Xl2C9
WQ3JPC+7gr2dcZe9yq8RPGp1GTv8oLq8OeEwvXBZgz278we9dJRnvZD+Rb2Vjkq9stYtvbbfNr1nIz+8TDHEvZxBMD2es9S9ClAU
vYkJgb2cEoi9qPd6vJ+OU712jRK9n0IvvckeX7tMbuA75YX5PEbM2bzyy6i9oDQRvfkbkb24E5O80hq6PLRgkbzZvZg85EziPYSs
+z1GzkQ9GDjGvYLFZz2WMdy8+C+9vAyLeD0jl6E9SEbkvTgDm72WDl2+F7+GPLXg8b3xINe8/GLdvKY1uDmzm2+7vsnCutCPkDzb
VYO8tofuPS2a1bxiuxQ9CQDXu0vD2LyyG2+9fJXSvNoQijsgtY09mMM9vUIPkDtorpk9rJCNva081b3BZYK9d8K3vEazRT2yxRG8
hr0hPTjVFT2FsNq9GiSjuozvJby8p5w9GqezvQyhhz3Y7uC8TqaevWXG6b3OcF89jJxLPTjg2T1wFaI9Vsy1PbgAn72oHkK+rA0s
vWyshr2l40+9TS/IvY6/urtxTk888/80vpiQxL1Ewwm+XGDivVcNiTy5V369gZ6NvTQckjxV2KU8CGa/vGMnNb7Kr0C+80RAPmxA
2zt2KIA7emQ+vZIAlb10NnM9rYlnPXV9xL3XPU+9nvHyvObwJT1gV4C9skkcvVA5nrx4COo8kppzvOX1CT0u4hE9kv58PZmtgL5f
pTi9VPbhu+VB0TuBipy8oKoQvRXQizzb24q9oJahvG+kqLxt6D+9IYCfPG932zxxs+i8vggTvVgc9TtTzky8BexivSsauTytTo49
J8orPfQNbb1sqUA9M+NMve+lib0Fv9U8HxZmvVlENz214zk9/Thzvf0ZnDxRzsm8PlgovOA42jvcSt+7Hk9mvTD0iD3IgY885vlm
va5K1zw1QeY7KCK4PDi2t7snRUo9U7f7uzCZLT1/QCS8tGM2PQz3TrwytWE8Ss+DvBe+BL3etW+9gNkAPcd1Rb2BPIU8aaysPDAw
QDwrtKO95oAGPDHJtb3qSpS9DJqbO7uKOb2ZnQI9TpcAPbZimrx7SSC9GjT+PBC/Gj02J7q8FuugvQ1LSTxOzJ68omBkvcNWOLuT
XNW885NuvFH6RT2+0b889J2CPDYyhTpPftW8jgkLPM/xn70D6g893nEXvIY9xb2uLgi9mD68PCSlGLvDieo7kDWgvVPWk7z59w08
SymePGW03bwSspe9noOwPCV3ZLqQoNQ7i5AOPZ8YdDxqAmy7AJDpPO/FJzyH7KQ7tdl3vXy6pjw9iC699VozPUF84bynXJW8PnfM
vBN1Tr3HfuS8Yh6LPMSKTTvSqBa9m+mTvY648LyNW5c8C1z3vAD0tLwLMIO97+0IvaPxB70AT+o81y6NvF3FMD19Y469iexZvZQw
wDtmLFI8l1UgvQpoPzyV1ki9os9VvQ/6czx/J6y8TSJ4vWHkvbyNlc88KSkHOzJd37yexLy8y4Rlvd2KJzzcgWK94etGvdBB1TtZ
gd27HbSKvKg9N72qf5S9hPalvEWTAL1a1xu8Q6cDvWZhtbpyqGS9UwsBvWOAGL1JAT29RnMJvBYFJ71ubS29IveMvBe/gTrVnDy9
GgQ4PGCHFry1Ar88r4XzusShKD1pJX299MSWOzs6kr36Sl48kuMfvab+Fb28dg09/1QFPZdgPb20w3C90ZtBPGECLL2o2Eq9Uehv
veYILz0v5De8XjiMvPtGFL24mw486k5zveXC17y9MfS8QWWuPOA6xLyKF8+7FIKoPNQCBTp6FqU8jDMMvWkmtzwZVQC9hmQ5vP57
Q7wk/Bk9RwK3vD83V7y8Kji9YqVZvT7dKTw55+C8K9gYvfnXBbvXAU47JQTlvMjBwTygGvg8XG2Fu60DSr3jMAO9GNgLPd4vMTkR
Dom9oELwvETFrjsBewy85NQBPbt3lLwCF7W85GO2PLNw9Lyl67m7kvE6vYwXEr1InWO9V81WvEorlL3SCCA9oUg9vT7zeb0uTvO8
IuQuvS4BNb3Ks1M8xUyLO0rBKLxoKxI91DAHvbqVhLyKsEk9dLBevcvpCryqCRI8T2tYvVvvLD2g5WG96kIGvWzPbrw2Ztm8M7Y6
vTch9LwV2VW7jRqHvQP+Yr3TN8u95khWPRS74Lu0POQ7A5ZzvUQO0byxJsm8oWFOvJeNIz35/OA8SdEavZSCDr0D1IG91D4Dvdzg
3jxCaM28JmlcPKZlzLyl+S492F+1u4aqebuSMP885mTCvEu8hz2lkHu9GqQvvJevXD2p3NS8eCK0Pd5X4z2jnMq9UL7LveeMFL2o
dtK8rSUvuwc+mr2ARju9ytJNvWjZMj0fZcm9UnuMvdA9+b161vU8vBMZPZE+5706e9+8Sf2Hvotmab24sV29RKvpPXr5H70iUqQ9
MOGIPRTfKb2R9QW+/BuCPcwQUD3aIwc+jDUwPhJjtD0LbRo9iA/WPHf/ub2kK4e9uxopvQocqD290jO9B1r2vW73tD13YDI9mGiE
vaEL6b09n5I9nsW8PXEpKryEqCW+xohFO5T8NT1FfPi9AfLAvXq1Lb3UU+Y9hO8rvexypj0WJUq+ex2JvTrJDr1wz5e92Ur3O5BC
KT2av1K8Wbojvbhc+byzCSW8PcXHvVCRRD24yjA9Whz2PaGTnT2PrJK89pcIPlVuOr2O+nU+PYiTvFQgeL5YU2k8JNjIvP8zt70d
EPu8M/wovh7sh70sOYa9YG4RPR0h1702f2a9xhqjvZiVZL1uSqs8iAIwvU/zzr2tQea9+u5CvcpP4L3eSL69zv7kvX+qYT2lCzU8
1p+dPMRQBr0+m668LJ7xvVVY1L3YtIM9ieUnveR83bycJDK+TL6gvXbDFb11b2U94v6NvZWVl71PNRM94mLHvNZOtr3CUIG9slVp
PZw38LyUXaC90nUiPBxxML3/uIe9rxKIvTwVkD0avAY945SdPeIR7DwuJL48EMilvPjiyrzL6g2+WIpWvV66B72lnoe8ISwDPTdU
K7zK55u9Qix2vVafAL2nsyk+j2AlPYMeZD1ZC1U6vIMOPnry6LtVTuu9hKD4vQxj/rw4hly9MeN7PauYFr0FkI09bkukPaI/oL11
z3K96rDHPQFQJDy8gIU9lf3ZPF3fvbtlWlC9+uQZPvJRlL0/sQA+nHE6PWmk4Txq7Sw9dBBRvWp1rL2gOMK97WHbPeUyuDwjGKs7
8ZhIvWclh7z1PoE9e5wFve7Nvbx1MLM93xMmPO5r1jyucMg8LCZvPRMJuz1FxF28GmGJvay10rwdQDM9IuLrvYo7o7xk6gA9EHCc
PHe9Fz3iRQw9hBMOvqmgATxdYqg94eCOPYPTc76S/IY+gKwbPZXXFj6Lr+o9ZUubPXYPXT0mo+a7ctgTvrs66DzFQuS9XQY6O5RA
a7xMsNK9+YiUPcUtLz2WTVG96DisPZTz4Trw/HQ9infqvMKdnrtQhDE9Km4zPRpXZ73n6JE8IJkuver7fz0O8Mo8JpiUPY7JWT2w
MPY7Ls20Pf4wobsJF4Q8bc5uPe31AD6ehga+lB6FvGzgo72i7+m9QroGvpfLzD0qgMO7BPzcvbJKXjw27cM8zjADvh9BSL0q7eU9
SG8QPay8kbyNAAY9BNbAvOXFgL0077Y8GgSXuyDsOT1jJTC93NSjvJtxwL3ydeO75dnmPQOaXb3sGZO9rTUsPAQtHb5bHpw9Z92K
PGjo6LyZJLU9CfNqPFKplT3phRS7EkkbvpvBMj4iTr28o9r4vY5/4rz+WIg8sMUGPSj2bb1ReX69ikguPEhzfbwmGxi9gvB1PIrk
r7wszgU+WS+7PY8VQ7zpm1K9MOCaPZcxIT0gy0i91y+zPUr9az10Dpk803igu5qspTwIOgE8r+SkPWA6AT7jg989EsN7vX1euT3T
2YC9JmFpvWYxnj2gsD6+SUJEvQzdlT2s3xS+McQFvQDrir1qtMm9BjKCPMAv+D1laPw9idIdPTOEGj6qd5U6mRDPvKzwkTwF4ds9
3iXEvM0I/7zypLa8mUEXuRgCdr1uEIG93iEtvd+Y0z3UPpE8UXQVPX3eaj18unQ9xlncO6PNbT11Rle8qp8vvQaLRr04qKa8sIoo
vMprdToUdYc9DIaqPZg9bz2rAZY85BWEvWZvlz2kZRK9JUuzvQE8ET6jo8K7jBl+vOIHc70S4Ha8zC48PXA3kL1AWDG9Y7YLPWYz
Jj7Fafc9CSFqu5EwqLtEKC89lSIjvALYprwUg06+iCSxvZlqPr2hEDQ90TfZPEMPN72NFpq8UI4zO8VgCr4zgpK7QkRKvVp1MD0A
7y89qGWMO4OeAD5Vcq08hczOOkchsTyViRW9kfNgPcSK6T0we9C9Kl2BPXndKz1D6qM8aF33PRB6pb1yNtI9NCwnvRC0Y7wC3SW9
3Q+KvNwIEj3r/YQ94NGUPA33HDvjy489hy37PSAQKr2VPo09KZEDO2z7QD3Aluw8pMaGPT4eQT3Ao6o81cWPvWo6lb0KhYc9KXK1
vLVcnzwWWuy9edNUOwHVS70zBJM9j4TnvNfhhr3K4t09Wmw2PN4l1TxU79G92Q3DvRlV573n2pm7Q6MAPTHMI75IQZ69J+zEPVSE
BT2Zp0E8VHd+vbSG0b1esq486qOJvWxq2D1A+ey9s6pbPXQ3Fr0k+1E9ngrlvAt6frvSqG29tCWGvekQuDrXePS9J8V9uyAlA75e
sYE85GmQvZqKkr2po9w6hTvtPLJ4vbyayLO97Sk2vinqg723NBy+3eUavSQe4r1jvn89PL6NPDGDhL0LzZ69UaivvLg4Pz02D0i9
DZz8vYrUrj2ag/+8eqs2PeXPcb5udws96/QQPfKbGz7oCRi+mhuSvHCdOj2ycXa9qVa6PS6ZUz3CA609mMCrve29Eb6I5ia9ihGU
PRukkb2iy1m9FA70vEVXgT0ZgKG90ChuvfqGDr03uLy9wdfPvRoklDwm5Nm9MzUlPncGuTzEeGc9Ik27vdUtL7qC3xS+dd0WPbog
mr1vkWc9fOl/veL1Cr18cJw7OhcuO/XjrT2oJ3k9igSlujmjm7ymGMo7ekHAu925aT28ihq+SDMKPrRsUL3wzLe9C7+Cu/YoML0G
nUy8RJ8fPfwlHz3FzN29hjTUPJ6Gwb3Wiqu9qNvCPF6uV77cH489HoujPCKjKD1ROrc8rNDRvfD2kz0u+Le9NbMWvgLfwb0SBpK8
LXgcPR6KwD281u28sBlqvQI/Vb0u/rY82kHsPBqU1z0/sIS9cuOrPQDCTz12mBY+XQW7vJLpSjq+VNi8qcj0vfT1ED10c9Q96ddw
vhYwrD0bQfi6ae1tPVmfAj0drA69QcgPPa3xRz0wgp09FvQRPYRBED2XfbY9zr0gvr+sOL0cLR287oD6vYuDJ72Dd047FYmfPWi2
L7znR/G8SzJLO8DZ5j1ucWg9zoGIPZ6D6zzvaCe9pp6JukpMoz280RQ58o/NvfoV7L18Ig693GUiPI62gjzJ/lO82ujAPdQMETwI
ICm++qH3vWxF5b1jfAW9d7OLPeooNz1CM+Y8T+KaPEyXpb2kQZe9cKZDPDYqnL30xZA9TOijveifwr1pmxO9kSTauyHCub1Dksk7
eR4FvJG73TwsgdM962CBvF4PtD2Cf449Vh2XPLTtmL32DA48um1sPT+177q+J9E9DR8Qvg+qwTpWnau7L1+TPJErk73ap+S8jIW4
PEwvGT4LKQq8WHccPfW7Vj3wU6+8SLJ3vZQxzrxzfiS8htvRPe7LmD1NasE9nv4pPo0y1j3dyVk+Cg7OPU5RNT7OFgE+RzbSO1H8
FDzXBzI8moDXPE8jC71Yp8+8wuHnPMSOcr2KXp69AhTOvTqHfD3lW6I71r58vSzx7rvAJ8w5GkXaPLcwcr3gOAo9n7/GvDI1I70x
CBu9Rk2auiwu7b038KQ8PBrkvaYGCb3NR887cf9rvZVS6L3h1Cg9gbPAvEC+pb3e0Iu9WC/kvYhRBr77sgW+fzS/PBVTPTwUrvQ8
5eF6PUcj1ry6Iai8yuSMvduIuTzZtai9764sujQgxrtHdqc82AvaPIoFfrwiZBK9VdTAvMSCnr3Xjiu9Gp+4ve5jzz3aFdS8HiZj
vWn5PjzXTW69VLjGPAHP7L0py0682gPfvNb3pT24cDc92UMgPo+vgT1O08s98t9YPYA+cj1PVrE9pVieux5fIr1SDFu9hIQnuar2
vb1g7o294/9Ovd398bx7hWY7kD5/PeJyQb0mriK98copPRxIET1WJOy9wnV+PUYHILy4vOy8fjIYvVUpnbwOFDO9dzB/vZc6g71C
lVS9CJoHve7hO738Opc9+r7Svcqq7rwPs+a9+MglvRwXrL1UiAO+QphXvbpsF74udfO8ZovKPVhxsLsNrMQ9Lw8APqPtC7s+ujU+
wIR+vbpaXz1MqCs9wJiTvYBu5bye5oG9TyV8Pdfphr1Ig/M8rKF8PFpWB73EYbg81kI3vSRFnLw670S97KjmPRKrhj1aQ2Q8zS9U
vU5pLLwuc1682pLbPP+DEDw2xKA6/FnyvSaK0r3eJB+9tUoxPBBYo70vrV69rBOKvXTHAT2ZAXQ9tHzBPLMHfr0RjgS9bDGbvO54
sb1/aog8IjmnPVnh5D2bAhw7AayYPXetMz3GKKw9TvIyuvXIVzzKwjK9gTwWvAsiWL1YWjI8FHKSPKeK2LxOrKk77+CCPWHSXL2Y
SuU8GucQPersT71Ymfy9MBlPvbi8Gz6p6Ak8mv0APZ+uX70Wdcc7BQS/PUqRTb2aRcO9b9o/vqwgAr7HRPK9bgHmvfAFMr2GHrS9
A5YAvbg3dj2WuHy8U62GvRY0fbrGz+09ZR0FPcjhA72pgGg9Djw5vuX3eL22ldM9MoqOvajWw7vO6Tu+Bl/DvCSMRr7gSp28m1bA
vVKPVj1qRZY9JLHNvXa31jx/yHM98yMIvj+WJ714c3W96ujGPRVkoDteeJq9nGWdvMVMFr7qpBK+FMuXPL7TB76BZaa8gubZO/l6
tb1i6328fN40PXs3D70Zoeg8KiyePSxx5LyBotE98/+7PavyQDwNKY67U+gZPHBAjb1kxHO9GIvjvIXfqTpaWJ+8bMeVvYjb8ryg
l6A5gswbvWKTyz0Vbhi9wOr4PPwvF71iUlY9fhOaPEct4z15N5A9/c7DPdLXvD2QUby9sMGjvABNmLyfFia90llePGhaT7xpwow9
wuyOveVx9DxtLAC9X4ekPNq7tD35O6u65Mf9Owz/Dr5yRgY97SQXvoC+SDzWwEq7PB4BPSLLAr58Z7g9tiuSPXIiOj1DKW06G1qE
vBIOQ71jLxq9+I7fPXN5Ur0zHR49MrxOPL+TuDvb4g69+nFYPYZjzjvQdym9c4c8PL59wT14x4A9cGXEugAUxzxMhrq6XdvkPHi3
ZDx1oCG9SG6Avf7pjr0arYo7iwBEvJrogLygmRa9iBW5vdO05jwFAcY8ZzdyvUtR9LzfWIy9fI/ovfLMjr1qZaO8iyYEvVvipbyw
mjQ9pIYPPoR0b72Wtqm8fI8RPsEhsbxHMJC9tUrwPIruGTz4ZYG9jHeHPNb/njuIVtc8VpVoPcfq5r2Xbf+8Fja2vAzMvbzAM9u9
BoaxPeU9gL3+g8I9nKruPfnZzL0yBvu9VHtRvRcQc71EHiu+DQQZu3vp/z0v4RW+p+kOvjvjF70Q2Sg9DTq7vdowTL0ClKe8IW1g
vqqjrrt11iA8TrW2PaFd1Dw2lum8WszCu5hepDwxzJk9ePMtPBj92zyzOQ69TSWoPPjQkTwC9GS9tm5bPSefIzyqzwe9SOijPUrE
4b3Oq2S8GlgmO29YXT1zlUi9k8KUvSbz070Er1Y96eUQPfxxtTxkSK897czRO+/rL7ww/c480hqkvP4HFb0Degw9w2jFvAQ7K73Y
VFG7iXyWPeEL0Lsats49bGdIvRw4kL0cRUQ91AqiPMgOlTmSeC2+gsHbvIGwaj09NAY97jybPYgcYTt/JU89QNiIPZoW0z3ceQi9
DQZkvHQ+Mz3lN7S81N8RvMjRZj2fErA9Z3L5PXTldj0bd+09+rHVuyTblj3OtY69Cv8DvqyTDz2gKwu9cp4vvQRcUz0GxaM9SV0r
PfRglDoeT8w9zGOAvQd+ZT3Qj+G94eeIPQDyJzyotFc9lHESvewlzD27JTM7ZDM3vavD1bwvwYU9Xu4DPe7drD1Xnfo9Hqm4PX6V
2jyXNGA9LTRrvPZ4g72Oo8g8eywUPsyjFD75Z+w7vEyFvYYC8b1Xv+47K/omu0xEtb1OLn079nwMPfYp5L1cWYU8hG3KPGjHfz0h
l6M8bbQ9PQf4kr3MR1U9FzbnvEYWaT1f+e+9kUnuPQEdQj3Y3hO+cT1vvLRAPz1jyz29QAy+PJWM0zxmpii+hDD2vTu+Zz36IRo8
iCLYvFRntD2ymiQ90yAdva+MizxLY+y70VIkPMuUeL2I+Pk61je7PV4uhT1dMmG+HJ0SPU19fb4KPdm9FiUJvcGgLj1xNzK+rZFh
vFxS0zyGmXg9j5UovuX3AL34zQe+AkR4Pdih4z3E+rM9uEtfPES8eTyYzlc8eDb6vQp+8r0Fzys9BG9qvRhKPD2o2bK7qJC+vROM
Ob0BCs09aQhBvC9SMD2KXYi9mefbvLfzHr1OX3e9PXPavWL9/bw8zy2+VWYAvXJczzyGBas81+HMu6ilkDxRRA8+Ptj4vW5kkr1o
q/87Gp4TvrpEpjwoP+S9RKuFvZ1WwbyYz687ov4Qvn3zEz6zywY9+ygovikoRr2y9CO+4oTOvWxhmD3GzxG+XBigPHVnqj1d6ia9
h//cPRJRlT1ny9K93pWqPOBhED5UBmu9NF/Mvdhfyjx8mNU8Jbh6PCPBMb1aVgG+9yMPPTV0+7yl6xE9txg4veBbxLyetwq9cAA7
vvMZ8b0AlJg9lxOpva7oGj662SW9yPv5PVLpsj1VL4S8FP8EvW0vmD11fjU9MRUOvmqVm73/QAO+NvesPSULaT3q4au9Xjf6Pe8w
pj1C7sK992HIvfv3973Xrro9Xmj+PerOGb7WlN09lgS5PCg3Eb3oR1M9HSs+vIptiDwz0Ne8CW3ZvTK2ET7BXUA9FbMcvRLTEj3b
e287dkL5vfRppzzQDuK9akeQPYT+lT2wcrs9Lvw9vge3Bj4HUYy9FurGPazSAT5AIao9ZSOmvGLVyDx9Tem9YIeQvr7FGD5mY7W8
ujlSPRtVgr2kIy8+wMw8PlPlDr3cNn69th9TPX2y+Dx8g2a93gIpPhaAtj2cKS49z8oOvAfBnjzRwlq8jXmOPHQNWTvHUJS9uv27
PfFSdz3Wlc28vDWSPYbHjDuI/8G88uzCPa1azzuZRTe9Rf52PRC1nbyyP2y9LC6+vSrpXT2c+Zo9zkH3PGRYuD3ZP2I8hKWsvRFU
iTwlEJQ98XwpvZxJ4D2zxm69H3CsvWg/Tb1afNy86Fj2PTWWCT2dEZs9ZpaBPQZDQLykFQQ+VbYPvMgxpjx+DaU9Xvd5vuMODLza
0Ki9vM2gvf+7l71KbqS9AQJaPUTDAj7P3VM9gk4bPDJlRL5Cxsi8luY8vovBmTzsqPg8lep+PEenB7524+k8tFfevX63P72xa5y9
fwK5ut5O6zyuYSQ+sAqRPDw3PT0G9v89uTYqvmwpsj09IkG+STRovZm+Az1U+Om8jE+1Pe6gHD02oYM9BacHvYxyJL7xSIU8yRuz
upFwfr3XKeY8YptkvQvDDbycdse9YHbUPe8W3j1VOpM9b1DbPYCBc72Eyc+9KjKKPWY9zzs4Oei9mlnbva4LQD0vK9C8hPkAPhD7
zLyFAhk9IN/BvfjTFzwl1p49VhMlPTgznr0uFC++STNGvVXnDL0gMdM86NTpvY7P3LwkNh8+CNaAvmNE8zxps4U9xNZ7O17iAr7r
deQ8GnLVPaZpn70sQzG+R9EnvG6Wh7t9rna9pW8UvadAPD0ZoLa844zTvXIG9j0OYZy9J+K6u4VFjT1MMkS91Ll7PVwXpjultK89
j9h2vUXeDD3V1su72L/2PchMsLvKaKw9yAnJPPIyKDyXt0M9n2aQvcjdxL1Obnm8GGGVPa+JLr5HVCO90U0JvhFRDbxJi/+9JlQS
PldVDz6qaJi9Iqw9vbkzpr0pNPC9qJ0SvVxv+TzKrdG8NFXJPTiKgj0GM6o9UJfRvKc6Fr474UU9vnuwPQuxz73BQnk8R+gcvZcw
nj1RWoa7H1AcvlIfsbt1W6S9McoUuwTOnb1bms88TD0hPToXkz2AZZg9dyT+vHS/CL6/5MW9qrZ4PS4em73C3ww9nnmDu5jM8L00
NpK9JOg2PX129LyvE6094DDkPT2yezzK2YC9+9TcO9qmdr32ZE89amSYPLldgzz/Cj0+MTymPDjSFr4gwZ+9x1U7PZkVuT1vLJM9
Cc5CPZ4PXb0/RHK9P9kPvY7Hnr2qPYU9cEWOu+j+WjztGtU9qz1KvTU6EDxagDK98YpovfTwlL0IZZo9q9IZvWxcsT3Ge++8n2+2
PYlwZ72qJ6e9WAkdPLEaB76ZJoQ9ihm9PZ2Pg73Kruy8pQOKPfImDz0Y2q+9BYb1vMxStrysLw28TvyKPbeyA7wapSu+mXf+vNBK
Nr0PLje9+FXxvLLJQrqIC0g9nikBPkbSMT2Vj+U9FbgNO2Znjb3MqOU7VGChvTs2Cz3szCC9+m0gPQ7BVL6CGVS9+ub0vZznrj16
yQ68oDE8vdDh0b10QQ+95We+veElzr0KOxE9IobnvPHKCD0YjQm9wcB+PbBXAr1rbIG9+vPGvaw6tr1m+Q8+lsGDPW1rrL3MH1O9
YgCLPPtZbL22Xw+9/mqNPWXfVz1XOio773dHvAWoOD31yLu9h18XPf4rLD0EY7u9WskWPVw5zj10U6E91Bs6PZ/Mcr1qOwK+NW1H
vMkCHD3jBCK96bg9vvhCgjzJ/2q9qjY8PdcgqbzjCBW+F1mDvNPwETpQ76Y9Eb6IveVjJ74PHXs9RTnLvMNWVD2K1pW9XcNhPVgT
6j0wdZe9eEqaPQn2Mz0yBws9S3N/vaIrBTs1XkY8a/MzveSaQL3drk47fvYqPXHu7z183Wa9aNpIvfnyKr5CjGO9hmo1vITZ77x0
EAm9CJJIvQvA7Dvkwxy9IbRYPPc/wL1+28q91YpVvD+SUzz9w528mVCVvT/JML5DqSG+KtSqPdpEVb2md/q8AdWjvXqHJL5ak/A9
3B9YPZysm7sgGKw8ychYvbMY5726Oe08/ecjPatwsDtPzy29AbkVPh12GT2OVx4946tfvSDkob12JkC9qDSGPeTvND2CTnw7ZMQT
PkLiBb3mEaQ9cl42vhElvD3fpDS+GvEIveibQD0jSeI6qZqwPGl9irtm1DW+Xah9vepukT2iKsE98YMAPP6Q0D3MhK899IYcPQNG
HzyAC1Y9t2fiur+79T3wQmq9/kakPKd7R7yk1VI+FMiOvgryBj6eKFc9otV1uwfA3r2Dksi8DcIQvbATwDuCs7U9Zqi1PTpJKL0c
lyQ9WYGhPTk7GD3hPkG9G0TXvTT6mrtPcra96kfFPbalybxCmUy8NdKAvdzT27y+Epw7MrYDvpreVr3yxIC9yLT+vWOqub3U/W+8
O+LEPQiEeLz99BA++f5fPcZrmLwlWP49Mc9Qvnc7CL3jFKq9bL5lPNBfYb4mXp89WMTJu161vr0EIwM9/PYhvnyAKL0+uXq9YfS4
vJXTpb0hoSs9HrZQvOM02r3Hb4I99sxbPEsxAr1TAMg9XseAuznQPD2rQdU9kMKouMTV6T1v2wU9frAxPau4IT5Ox+c9FAP9PM4h
Bz0cpY884Vs3PDy2vLzGcbW9j4lPvIaYKz2UT/Y70sAbvfUxUTz6+868ie9lPSrTRLzSTeW9LDvWvJK0jT3N8ji+cB6/POjrOr2f
+bi8LEauPUo8PD0+0ic9pmvaPNfZC734aaY9ls1YvK2d9r3qggO9ExcLPQYGu73vKpo9+oNdPEdGkzz5xhY+2Ic9PTM3e7wiIFe9
8lufu6SAITku/uE8hw4PPdiXsb3GEdG8vrXrvTi4kL28Sw690YTQO/P3mD16m3S9/CwGPdANoL1YHU29d40HPGAk47yzmhg9Ckwx
vE/injuM+Ru+wcX5PNQoLj2yhBc9SBLEPbODTrzD2ic9EIQDuzDjkD2vj9c8jfDGPPI3p71qdfe9qsdtOmkkj72iWZ09WgsRvVVy
tb2lXD298XqcPfQdnD1iXFi9v3CsPUOLdjy11jY9nhk1voo3fb0Q4GC9u2x8PaKJUb3s4MI9hsNrPKOfgD0cLDW6pDQBPWADtr01
Fyy+2MgWPedZLD3BcOi9CjPzPKcVOj2Tn5c9OiGAPQAygryajFQ9n5zMvQ/QTr3ry+48QL40vbjHxLwL0tU829cEPVN6yby3R5y9
8xZ3vTs6dz3KITE7CAcUPWoOu7yUWJc9h733POi3jz2brCu90142vbS1QL1N0f2836i9vFjZe70iRo89zpRovV0i5b2bgie+3h8C
PbepITyKlgI93MZ7vAT1o7y1uQ09QcY0PUIZiz3GqSc+6ZqQvWqGN71Ud7Y9a6ajPUh/PL1u6Xm++OGlO8XQAzqfu269iA2tvYEp
oLrghoE9Q7saPhh/NT6n+d28LYIkPhxzpbzqYJG9iowUPa+mFj7EBto81ZKcvOMotb3HCLQ9nH7ovXRC0b0QcJG97EFHPMjRLjz0
xDG8cxq0PRKabr0Njgw9PdlmvbfGtb0L6AG9izEbvgCwP71b22y9p33APItmM72jYfq9SYCxO/LRZr0o76O8viTCverTjbyU7qo8
oMlvPeBPmztTgRq8IkYhPeBJTjhUgNy9Wc0cvVKaKT2nnT28u8j6O0zk7DwnEhk+eaAAPel2vTwWrZ+92LyfvZB36b1AEKu9Q+UB
O6D29LycJfY8P0fOvQMUPD03A4I9ik1DupyCpL1ahMa85CzUvWOpPb1Fbwu+W9qJu0EjjT19uDs9e7kfPfXkA74lPGA9VFkGvYa+
YbzqtLs8Sp31PSAURL1zh7A9stLWPYawRDuqYS69mT66PBCI/T3NsMK8YoTLPYwSyT1Q0FY9QC7HPTsmhTxu1Sm9ZWchPaWFlTwW
Qjo9yR/mvIeAB70VtqI7OppQvWMjjjtFKCI9grRmvGcKdz083wO+GjajPe6ZCLzkWeo7X9v+PS/nVz6c7+M9natdvK0Ker1sTCm9
kTvOvIsp7j33rxG9sB0ovcVWhrzu1HM9xXEQvax+bb07UNW89qycvGyDGjxg3jk8AqULPS+dHb05ptM84zRFPdp2Rbzcc5w8SvqE
vNzh37ycLhY90AmqPRqDmT1scnA9xrdePVKaeTxNQcs8wnWVvGJayz06eTE9Z0CvulisirxgGNG8PP7iPK8AAT4+ihG9MBqLuz/l
rj2S9vY82iRxveT1Hb3xw+Q8WAAbvRqEnjxfGpc9DRGCO3Ibyb2mg8k97gmCPTZ+BD7zfoI7mbBzvBX8Pj2l0TG9GhsevHDSWb3u
zS290r88PQjGp71a9Gg8f44ZPGrDhD1eLc08oFAyPZ+50ztQdrY9LAcsPTc/QDus4/I9HaylPSevubxmloI9pLLpPTDZLT1vpJM9
zahSPWHiEz5gyp47tReHPStEhj1JWEo8CjsBvaiGED5Jdow9WvYIPn6LpD2zIf494OnKvFMli72C0/s8NVmmvaSQFr0gcmk9/ocZ
vWVkQL2b6p09xBzdvQY/3rpr6+K95JHNvXab8L1uLY29lMwHvoSeb72St2G9uQijPJb6jD06B209EZlCvh6grr2RMbO9+OLlvRRi
u73WfS2+nmGzPcl/FLxyp407jln8O33nPj0UKcC8iwwGPmjeNrwMH109Cp8MvlbJF71vblS9qh62vdF84r26cYK9HEtSPeiGCzzI
lB48Ms6ZvZRbLr3LdKA8SudTPROb/7x2wIw84CsoPQrWVD2I5QW8B0Abvl5XAr4aql29Zh0Fvucx9L3cISy+UTQ8vhjYH75qZSO+
Mu3TvT9esrpyW2S9Plg8vdiMuLyAW+K9BuZ1vQUeR75OLWy+1j2Fu+lKXjw0Fxy9KHPBPQvsdrswTLA9KuyCPUAkdD0cIas9Oy7l
vSloZL3Xn9C88A7iPGSUtb0qMPS90XWqu5m/jb0Z0V67k7jsucT9m70ovYO9DlG+PUgvKLtPxW49H0g1PYcTzbvy9uU9aHcIushA
xrtQsDO+erMcvXfYob3fC+e9JiPQvaJGEb4ciKq9ME45vdNZKL18BBw8cGZFvcJQHL6M4oc9MP8tPTg5L722Mbi8Bmcyu/DbxbvR
tyM9i7uPPbJjD72ZPMe9TpQQvN/3PT3ADwk+qaImPbpopz0oLP09QBY/vOBYGrvBtjO9z9B7PXbGpT3ZFg49M8mAPQ6burwEBUM9
/pxqPGBoh72gcNW9SYFXPSEfdLzm0p49ls6zvan6Ar4vVYY9munzO7CmYz2mWgE+zqzXPKGtTDru6MU9nKxyvpSiCz7N/fM7bs71
PbXHIT1S5sY97gC5PRLGWj0AR4i92B21PZHYi71M19u9Wo6au0ESN70YbJq73DIzvt1NnD0uNS6+BEJZPssSjz1K0Ka99qHqPHmO
Tjyg/0o9fcSlPXbHKL56xrY87gPOvGFUcT0vPTS77fgXvHiW/LqwOwe9s9EcPAX3yry56hG+UtpuvYS0xLzekpG9n3ySvVRJv70e
jwG+PpmhvkOX47wP36K9nd9GvcobUL04xky9Ft+hvBDco71XiU490u4lPR9Yqz1VORm+OeM6PTaJvT1N66E7w5GvPTe/gL1tgyI9
1NCCveq4v73rRIC94t0cvT5GXD1r6ai7fb/TvGdA7zxTO008dyCovaHTCb2LdwU+vHVQPcTyIz3SFYk98lVkPDNnbjzTM7G9Eiew
vYoxUb1WWBi9iRo7vWivEb6IyUG92CcWve3Eqz1eoha9jpd/vcR4J75d6hQ9NLiyPJQiej1oSlY+7tgEvkJauL1JSYg9dNYVvpEF
6T365iS9oPGCPdAmiz10eSs9Ee9ovfqCrT0k+ls9ET5xPMEKxrtZyJg9G8hFvAjajT36TDC9+P8ePVCba73SQh+725mIvUIBiT0J
72m9kuWWvapgpz1cWmM9q88QvY7GFj4Xg+28Vwo4PNHZ+bzxV+w81NPjPD8wSb16dNA6xElxPfDJCT4QwA4+4BfdPLhRhD35bqU9
zNouvgjPEj04QBe9BftVvWJtrD2WolA9uAlnvRYd47wxaYi9/lGVvb2rOD0D+H69wtjpvTORybr+hIa8iPL3vXAxKTxATz68IWEh
vdmvj73w3wq+Fpw1vmghUj389fi9uPkgPRUq0L3OYPW9wrqCvJGotToyGBi9Pw3MOrvBNTyVHIi8rqWCPR3C/r2xn5C77LqhvZGX
sL17C9A8puKRvYxHlT0qRiK9hMVJvW6IODy0ERo9QT+TvTLrU73r30Y9YvXovFzDrr1qth88bkJNPWxYo7t/K6g91M/XvQWAvrxQ
EVm8FI8CPUAjDj1SO+o9C0zYPCnb6r3KNvU8OiecPU9ZmLz5/DO+fGm2vUWzmT0Rigw89ndpvRtXA73J/u08vtCYPErzIL3kalk9
yD1ePYJfXD3nfqS9z+UAvibSND0JX1E8aA+3vVx2ZD1kR2w+g54IvsCjNb0agjE9ozm4vSira72uPNu8XlUsPp/RDD17ckc9Nil5
vPfSYL1QhAq5DOK9vYZ7Gz0vvvA9ZQu1ve0dhDwbg1S9OSUTvqfZMz0sm3k9WRWWPYO5Cb7g7iw95UkYvsR8H75w0PK912FAvVj2
VrvS56U8Qy8Yvv+vlj19WLC9X65/vS5BBj20iD8+IiyKvUa9J75eFfg9n5HRPE6oMjwSaF69uEcEvGxzfr3pdsQ9ek8/vQMggD2J
Y4m7UoWru5B/HD0QsNk9xLmfvuVmCD6kQZA9U2qGvsqoELyw4kI8xkGXvKJlO76tjyW+LI7fPBv23j1meLw80FKXu9IhwT01v5E9
JILGvZf3yT3dfHS9VZCrvML7LD7xDpo9ASgfvqjBND1qPwC+XYbpPd8Tbj3R19E9mDC0POxPh72pxcG5T8mPPLYUmD0Sy9y96pk8
vQL2Fr6uJ7C9pBmJPJRksb2k2Ae+oSF9vFuSIb10Zwu8N4+ZvQp1D762iEE81Dm7vFyujL1oTbO8oYEBvtLl7b2oxQm9FFYgvpmN
1r36YYy95WjnvWFkDT62dJE9mzc0vgY5zr35rXS+8tAIPYDZC75m8bE940+UPI2yIT0fEjs+SAgtvSFnVb60qW89jojcPISJVD0y
jxG9rh4DvshCxD0ibUm9AtYjvWeU1D1394A9QxUbPOG88L3FLu09FkrNvFqyrr3DuVG9Obj8PS7vRjzRyCo+wl4YPQS5ALqiNR68
NU/LPbL3gryKFAk94lgavbRzpTzCM7a9C+kPvZMOUD2n71g9ps8FPHqzYLs3lFQ9uCvpve6FXTt8WVa74DKNvc9nNb5fwFM8OuhZ
vc6zQT4Uy9o8dw6IPRSurj3uDcu8WJdePST5Rr0C9h28wGnPPYT6kz0Ptg6+5tPcOe5xubxXGGK9RDKwvfV5Mj7a3gS8Odlsvbt7
CL3Xwa89E56TvWo+sjykPKk70UAGPZ7kWLyhhRK8Xhz2vHt3iL30ZNY8eQQhvh5objyT4Gq7mlUGvCih7L27Tds6N++vPey4Jz26
U6q9j4qKO8eYyrstnB+9BuccvnIfFz09i6W8cW/AOxQUML6NYg89ft8bPRtMdb1/36e9t8jJPLpLxz00c/M9IZE2PUr1Oz2gWXk9
0rEovWMhlD3P8dO9VlyXPcviMTxKaDk9gRswvg3J2b3R9kO9zX4JPQQBkb2ImUe94o8tPdSfx71/znk90qnhvGa7Nj1ypvq8pPa0
PFmm0jy1bco7o3qsvS1zpjwqOzY9QTvHvUzD2DyUQDC9UzdBPG/9dD3mQiA9QNC3vQ0dtz2lwSM9I9qUPWwNCr3wft86mPpAPS5a
vD0Mfpm8i5itu2jn371rbPO9F8QePDvk/jyO/E+9ppCkPPJQ3bxk1LI9Cax1PKzkcr3gobC99ITSu1D20DxfmDc93LBKPVj2jLzx
O+M6jNbLPZrbyb3HdBK9NijDvVhVFj1Z1vS9Dj4fPePoo7tZkjI9WCqBvKz6Zr0gHCs+Q9kfPYNK/LvsNGy96P2Xu2o8xL3oAp08
Lj21PPB7uL1rxQ+9b+MlvSntlT1Fy646WhvZPbG7+rw9GQg+/dyXu83sszz12Ye9r5pYvR2CzbuNU9W9YYGDPFK9lz2rdw67/ExL
Pdg0CD2u76E9bV1qvU1irz3M8VM9B7aFvH3I2z1UanS9v1Z2uuirNTxdITa8sCRNve0NuTzKc4K9DKiwvWlXoDvkpI49nW4OPr5R
1z0UNfK82jUJPfRA271EO9s9Cvd5PeTHbruFcGm9hiOhvfCbVjzcIJC9uJV9PfJv873+7Zm8juegPYCRhby6K4C9WiG/PCTFW72n
vUU7DsC6vV4mh71QgM69oMGhvBOFQLypYYA92iwEvmcgzL3OZu69dFvsvSXttb2g+oA899mKPtpNmjzl0M09plNyPX9hxr31KhA8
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
"""),
    'res0.0.b': ((32,), """
ktabvNZgbjt255e8Lr94PGupAj3OHb07PDlZvbSh+zz1dQS9uVi+vLg50jwi6LC8qblTPEEkPLvwFpO93aQyvSqV97xK9lK8kCKh
vBOrHL0kdXg8IdYJvFVGhbxlRYI8OiVJvSLWtDkIPpO9EHFhuwVjED3cKqe86i7iPJL2Xrw=
"""),
    'res0.1.w': ((32, 32, 3, 3), """
AZ9DvSnXaj3Usg0941b4PHznDLycQNY8iHTvvcMKBL0IzoO84oC5PWtNzbymNqQ8ro4svf+r5Ly9WDU8v0rOO4AMlL0DTpa9jr0F
viPKIzwXOK6832/PPa45Gby+Nt08s6E1vXuSkrwbhSw9ZNq4vXqz27x+loc9RC9WO4Pqib3vyTM9HQv5vMNWUD3V24094693veeV
vLyA/M49rKokPnuahb0eJdY88prKvTPuAD3abYC8jYM3vdZFJr505zW9EO6PvZhZgz29mYK9LehYPbOTvj3Nkh89HH+yPff6ED5/
FTC9EFvHPJqDl7uXSq89YumXvbay1ryqD729HqtNPJFSfD3A/D69LLu3vMA2KL15YrK9EiD1uNiikj3GmKo94UiyPEYaEL76XYg9
VD3RPBLWELvi9Z09F7MEvq9rG7xoEh6+K32DPUdvET40K9U951kyvUF4vb2mMuo9cmL+vS3POLzJj0m9n6HwPT4Ms73Y2bG9Db3n
vNcxV73pcAm+UXK2PZ204rwIPQo6mfo2vCYpHj0kMtY8fTYKPeNkKT3VWeI9zTSzvX1uHD14ayA9CuqiPVo2rzynEyO96xOBPMwL
RL2SNb89OP06OsA2rryhqmk9dr1yPVA0/by64WU9iztjPaMmhDqpL+E9nlwdvZhS0LsFBY29pNEcPf8c+TxIU4A8dyBPPNpbGTzx
Uwm9uM8KvfQa4jymYdy7UbUGPpMkDD1KNx0+ioS5vd5P2D1C9bO8MsP0PQozfL2mn+w9iiY/vaJXpz2euLe9cAj2vI9fijwVzX++
UmYIPkoNlTu4oN89Fs+QvTM2bT1nZIs7DKS+vD/2Ub0E9xG8E34yu5t7NDsrgP88Jh1pPH/Opr37M0O+0ZKQu7I8y707G5k7J/OH
vAZxSj37PXe9lmRmPdD9ib1YeBq+gXlCvT9oWr0B3s09hJ51PMqKZ70UfNC9qlYSPqnW6buNdOu9L783PSFj/Ly7qpU8J+6iPAL/
YLzsSeA9OAiXvQdd1bxgpq67d1cWvchP67xJhBK+B2mrPRXyQrzt/xo9j32DvVA/Hb0hcCK+Fi5vPTCr/Dz00cU9CSQSvQCbpD04
iOW8nJqXvbSYjL35SkA9cyALPg93Y71Pj0I+oQOiveNPF74Qrte8IIjKPaQGjr0n5gm9plcXvacpdT2Mhz08wploPbi57LxydCw+
wLacPBktDb1W8zS86laGvSQtwr2TKpA9KT2VPaLeaL0cRkE9j2wrvbneG75UaFw94I2qPRyAjL0Ywxe8l9sfvWuHyL2vCIW9xwzw
vHa8Jb4YzNe8TMm5vfOPEb1KxYG96ZW1PRz7E7ywdRA9wnyyvJ9gaj3bA1u9fgmHPdZ/HD3v0MY66m0YuujIj7s0bIO89w/wvbLr
sT0u8I499/0TvpdmAb3ETTU9V+MTvQruH77/Dnq8nmbivSxZ+rxx8NQ7PKKpPXTBu71AQ3Y9LHWdvdLpbz1Gp5u9q6IBvdEEJDwx
KiY8/Mi4PTYVtb13RV094MSfPDhJkz2Ksby9ABeXvRlFV70ckoC9EjHOvYhdxjxuZQ69Q5alvSOsdz2hvB+9xT5LPajOxD1TvfE8
xXISvenkgT0ALXe8POERvKmrDbyKzMk7Pai3PbyGAb1cS4W9bRH7PX+TMj0oO0O9cDDIvDAJmb1Qqy0+HupPPXUFHz2eNwE9hCKL
PblqRjwGPpA9VvhJPf0mQTy8GjQ9+A4Lvc94Er0ULhG+Epi5ve5tvz1Sn6i7cBkxPQiZqb1xLZw8zo+PPb4COj3yTS693pmIOybL
jz3Yum27sRP0O6z7sD0v/IM9YTFZPBZrs7z0FgM8f6uAvdQZA77ul7C9dtpFvY8zKr4K9Ze9rQpSvchBe7zBJ9K7P/iYPMIowTuw
NoQ9CC+GvfoO5DwM5x29kOEbvbVpeb3pMIC8lReJvLCFizymzxI9zHuxPfrUY73eTeY9ywr2vVcsTDxyiz494dw7PGrDnb3w5z09
r6RyPalmXD2psB8+WM2fvUgWkzwc7nO9uZ/cvEEVE73eqP26wcQTvNRlX703p8K7uduRvdayur39U8E7G/OePbxSFrxHCXm9NWji
O7Q/Wr2mnh89sPvMvCzDhDuzlV09hLOPvRvZFTyuwTO94D3WPbOpRj2facS98IwVPPOpEz1whYs9C9mNvLht0Tus6LK90LPfvPKc
rL2e05a9AFMwvbYlujtatto8eSKwPEfxCD0QI9g5FGqLOimUs7yO1Du9nN/dvQRuvj3ESgm9sVefPQM2rbyuTqY9VsQkvjKnWD2t
3Wo8loR3PW1B+rtWwcY8zD13PbTa5bxGZs880p5IvfC38TxU1SI9Uh7XvChkGL0kwd68bTNsPQRNmTur8BC9IrvOPTYBzj0KWFa8
x7dTPZAXvT3TlVo9DE1gvLlFJzywuVI93S3rvERIBL3wdLS8nP8bvi7KWTwk9we+ktWpPcahGb3EIhO+wCAhvYb6AD4d4Ac92Ij4
vL61iL0ahdY8Rl8DPnTgOT2j7W89YtQePDzG+z1lxx49N1bUvfaSi72VUoy9CKBjPPwXM74eaYw8jeCcPcJIZzujZfG8Qi/7PAyq
Gz16NTw9hUvHPM2bnzwPdRI+hFS0PdHgRD3gRK49ZdRBPRv6Uz3C/PU8OYUAvjkfZjwwQ3o9iWHxvZ7rYryB8Da7yJyBPAG1QL0J
m/y7Pj5xPGBu1DwLu7o9wg4YvvCOb725LWq9SrQ9vfLtiryrCRu90iiPPRzrFL2Vwv+70xKKvGDbAz4wK5+9YKfFPAOQ8Dyfd428
pJqWvfBKE75aPSa+XzlaPeyRR71kuaw9NdY/PUALTr2s+sY8RJcdPltfDr55OIO8RfgtPdJyHj5OF3g93jOvPV+Fkb04HkE5GIQ6
Owq+1712BmY9HryqPbx/NL10cpu9FkPou9Bpsj1rF/g9Ey/ru9dS3L3uIKs9ApfMPJivgb1cIrW9/ownvRCWCj1QPhy9nhJXPZkU
pb2yp7Q9I8E/PVrj7L0Z5aa7FSitvMJf871AsgK+CE0BvZhpW7zy0x49rnPtPPhSuT2+1209d2UavhSOTz30NwU9wQQWvdBiwj3w
wsa8eeBaveFYjz0VYBW9FJXTvEsElT194aY9TU4MvXCZXzxBFXW8+JcGvRzMFD0rD708xI5RvDmpKD0kNP07TAgEvpxZLDxBBry8
V2M1vddxAL7m2cO9HpzNvaMe9Lw6uYM9pM9LPT6xIT0O5nk9llbWvB1g8D0i1ys82mrnvQm0lD1F3as9DrSlPATwary6vqy9dNdj
vJbFoL3fUYW78pnzvOxejzyZc1q9ZtOevJC5Nry0RUo9LF+wvYTDU7wi3Do7q4jhPPoohT28APQ9Xo9PPXc2+b3WYfG8qL2KvRE8
k75iwSO+kLBcPRr5ZL2ZXq280R4fPauaLr3jqGO7kteZPa8jxrySMqu8KMQcvPoBrjycg707WtGzO/w9kTxv7qY9Qz+hPddEAT69
yYE9mlOkPYrPszx+TMs9qOTXvGviW72w1No95qHIPDrWGr77uXa8XlhUvfbU4rxqleS6cg2GPPHVk73qVac8KO8CvozY37ua4QM+
hkagPYoh47zLdpm9ZeV+vI64cb1Hl+e85zWYvfYcbz04vOa76t3AvQm4iT19Hg895rLlPOXrJb1Vwb88pSqKO1nBjL2wP1A92FR/
vfdtlLzaJ7a7jMrmu41d+j2LSIu87zruPZyJEz6ULjm8hFouvWOjNr1ClS68rQR2PAacGT3Ylgy99c0vPc+lCr154+c86HKyPdIn
Mj3c0ee8eVTNvErbpL2gYBQ9/GZZPdYAf7tSCiS9PhqBvLIwmjp1ZFs9dWERvZ59LTyWG0w9LBfmvf1gbTvTTwE+MG3APOCrJz0l
t4S9x8o4O5ZSQz0zYZi9nu9xvUJ5MzsA0jo9xTbUu8ooPb1+HjM9gv/HPCOABb2rg7a7yIj2vRi/vjxVnak8EzPavNqyIj7cJWG9
v6QAPp1D4DxeDj29/if1PZ8Iwb1zHn+9/JVIvUMK1zxsfZ+9pjnAPdoZFrxqK0I9GSrsu94MtzyewzM9/KIbPZYDsrz88rm9nDe9
vZMKCb3ynJ08IRmnvMILMr2o2c881ZSIu62GCDsvFW49lD88vdA6HbuufIU94vhHvLYg3jsj2HE9bAHivUP9Gj04ekW8uAPFvcax
Rb7UaRy+PGLOvPhFAboSVeQ9Xn37PMMtkT1xPqg7iB6/vJ2TqbwGXhK9AKXavWjyHr5h9q09jkRyvU3MfLxXNgo9qySjvdcvkL0b
bAA8LrkxvSqJQb3Rszq9VwbSPcxmKz62h0Y+YxFJvLs6bb0mYDY9ZO8wvDX29b2erCU8FNLRuw+HL73dvgG7bj1/Pbqqor34j4k8
f40xPIn/mbss3Qo7ChJaPVzMkb0w8Dg7Wzd/PMVXiLwkTsE9GoW6vSz8qL3f5uG94PfBPe0BvzyCnJS9JZCYvWJJXT1VyP88bKtc
PAvCGb0vsgK9jvk5vRZm7zuwqCQ9186lvMYywD2CXHc7TPjUu0tojT2sDcQ9qnjGPE3vhD2Hx/+9T9PivXAQ67xgrcs8er81PVw1
oz2fKlc9vaYyvQH5tD3fbHa8SZfvvUvChb3UIAm9mKAxvDUHl7xGY0q8zCbBPLr0jz1s6709YojuvYq+YT1MK1K9lM6LPdjAOb5k
swI9KHO/vUM2aTsMZ9e9vrQAPq2FgL49sIQ9HasMvWWZKb4znZW9InkGvYOrwL14f+E5bGgHPlDtuL1Azsu8xTmLvRHRaju7hbS9
vsgBPv4A9rx1F2k8XAmjPTVJCb7u6568uucIvbwmmjzxmOm98c0evreUDb5TMa69Dp2FvLcbmbydiRe+XGKOvasLILyi42u8GDsF
PT83xD1UbW479oedPdTglLwSveI8qA7TvT6OrTwbXCY7Ew+tvD8yyL1wLtc9Yp3wuxilGL2/NRS9g1ROPFXM4jy2VL28qHLcPBOt
5D2fw6U9hMXPuS/Olj21KzY9BHTKvW1nbb0HDI295rD2vKUlAr0DHqi8VfYZvh4K4rwggss9Y/rPvDIz4j20oea9lYGRPX3auL1a
ZV89do6yvSqox72Nnbe9un8DPhTUXT0C6Ji5rcEkPIKVfL3C43K9Mdj7PF6Ghjy1dlW8jrjwvCYpBjw/xCg9s0yWPJ+tcD0IMJg9
26K6PWpI4rxvLhC9f7QrPco/mj36C8i93rK0PZx1tzw63Di9Dmg4vSkc17v23hU9V7AIvTpjD7wUoCW8BsQTvKhLVj1j3Bc9r73/
PHnftTxYzai8Yms7vHUEjjw6RvS8jyh8POTTV71tqj29JoK6vZUFLD6YWIS9NlTbve5HlDze6DA8Jsx6PD4Pjz3OZX29wt/AvGUH
4r0GEFM98zN+Pe1lgT2TOW09GFF/PVfhOD56AbQ9TGzJvONN5jyXGr088DWBPG/qs7wfi5E9eoU1vDIdPL2KTAI+WBSiPBQABzsf
kv+57EgkvQ7FKT5u/dS8Ky6HPXlN9z2ulBk9eToHPb6M873olS89iyUtvmK0Aj4Wfuo8cT6yvFf8hD2wc1+9iEoqvZKI2ry5QS29
d7SCPWCDIr3Q5po9sVeNvYCf171Kqqu8AC98vJD2HTt+FbQ7vEgdvXZfzrxnXFc8TOL4vSO4Bb6lwse9UiozvZWF4b3UqNG8E0C0
PD8FSjo43oq7ckSvPRh7hD0rC9a9FJuxPWPEazoQX8o8msr/PYyMCz0lZxC+6YiFPcgcN73aFNM82VShPTIoJzrAHp67uKSnPcoz
X731e/S6Xs0XvVKICb0goDU8aSICPi5qdbyeXoE88o35PaPrmb1S9se7ssODvS6ja71UOpa9BSumvUKSPD4WF7y9sxEuvK63Ij0r
6PC8mKMPviirGj1dNJ472dZxvXtmlj3y/JM9M5hAvQC47T05efw9OFTVvW6Mg71oSNE9UOdvvKae9rtjfcg8bE7xunBcjbz22ck8
TDwPvts/Zj1jngs9bGe7vOddqr2aRui9ZQmBvThWar15Ydw7ZHC4PabFBb5Glki9dtiiPeWU57xgag8+/H0IvuYlqz2G0Ee9nlOh
PS/8trw0PFw9nGhuPPZChr3Gnme97ImoOyHyiT3IX7a9saqtvGk2cL1Q40M9ObGZPCrmCL0NhrS9lvo5PcJk4zoqYwS9pGpPvZfl
mb2IkBc+n3HlvWWhLz05cXm9LvsqPSdyOD1+9JQ9nC3hPRwCRz4rJt49ytz2PT++ETw+u52+ggOavl6NZjru/E48TqSRPZ3CCb2e
Qm297T6Mvdihybx+ciG8D2t5Pdtud7372VS9RP67vczeh70yRVi9Pk+2PZqKBj4Qfr28X/0UPjMCJb1/OAk+rKZOvoYyVbwqU2q9
ec2WvZ+TGz6dxcA8nGQQPh0aTj2Hiq+8CrT5Oma2Cz7cHcq9bO7YvCxJUTuW8f69jD8UPeBjkz3ri3q8cCyaPUie9L2P1pw8M0o0
vf7/S7340QE9fVwxvrkqzz0Vbia+daHpvAQP6L0aUgm+YJpevVX2CL30ZMI81J9dPXSwpj2sgB2+VxEQPQRNxj2ilqk8aq8APZZT
mj2JAj6+MGQIvque9byAJMg9H3fOPX6mv73Fzpu9bIZePT5Arj03Nt69olu3vJsMhj310R+9+nZMPVGsSbyvRyk76M4OPcUSXzxj
oCG9BsfpO6JmEz1GaRQ9xLzrvVG9A70Ujts6/CO0vPbWuLxMyMc9tDkUPR9fDzy3yNM9JCO0PItkab11OPc9coJSvYhaab1dKEC9
BPOPvESQyb3u1GS9Y7tsvZfiobytBJ08A5GyvBJSID3UMo48OOJgvQn+AbxL3z49XkXBPacT7Dwa9no9Zs4evhBKBL3XsFK+5hxN
vikK3D2mYR69EoOwvcavbj07Z4q9YguxPWLRGT7weLc8xcr3vCzWC75tul49S2ubvYBm6DxTu6491ELrPM6gub2MBr28CwoBvbWQ
EbzF3XG9ckuWverrqD3nXno9mlfuO2gVer34AN29u36dPSUJs7yZ19Y9/H07PdoKrTzOEpi9KwEEPm6nxTz9xoW9cHy+vVf3iD3o
QYG++Ge5ur1JjL15Jg0+iRmYPWDtM70WnCi80pLqPfdu+zyAuxi++w5HvaK9qj30ck2821j6vZQK3DxVKFq7D+cavW0ycTwuc867
CNd+vcs7Qj04x+O9DPkMvTJ0UT1piEW+lDaDPduMk72NEQK9eSi+vPTLEj1JF9K9dnWsvcSnpz19kyM8lWfYvS3yAr1ic2q9FqoX
uswExbxoRtO9XCbavWzfgD2M8cs8KM5GPZ7VRz3yU4M9Ev3UvZksTz35BYm9QCY9vlWXHr19b2u9AsDvvakror3RGZu9wV+yPSPI
Pz5wvRI8KaQzPVDfeL2KtoQ6P38IvOYOqz1g4yQ+GvVuvWeBIr5O+Te+ympIvtFsh7yYvGS+9gkkvgppI73AKGm9GkgKPbrABzzw
ABQ9PRM5vpCsvL1ops69nMJUPNxuwz1R2Y89FAs/vUnSrr3Nijo8uD4MvdAAQr4D/Ze8eDQuO8oHM73upX09Yv0Jvd9jM72gFT08
cPHFPXWjlr3lX+w8apRKu8wH4LtGlDQ+D8c7vQmNkL25ROq9BaIKvYU9+D0IZFq9g4D2vWJqJr7xgCC+R/Invc5vAjy5cTA90gic
PQeowb2uCqk8lo83PdZoeL1Jmgm8JqjtPc2+ej1yP5Q9yXoAvjgqMT2j0648OpD9vLdier1gUmA9qZQcvkTPNL1g4NQ8+kwavaKC
XzwmiEo+44YSvi1kQb0QZri9t4+0veStMT3DmF89DaUavb1GgzzQFj24a73ZveRTGb2A1Py9pmOYvSiFt72Dni49Wi9SPT7tUjyt
zpg92aLgPPiC7L0nTO48Ur7FvQya471OFwK+4BiSvWlGgb3cVB2+POSovRpy2TveQhm+xUyBPTx5V7xEVnc8dx8svWgdkD3U8cY9
NOlQPD//tj07ktk8kCUlPbzzIb3qGJe9NN6fvdmAsrw0lIs9rWHOPSYbeD0NXKM9hyGUPCAQEbwOpfQ8XXz0PBnJLL0zRNM93SWL
vcxYEb625mC9vjHjPVvRcz24b2U8d6/VO0yI0jxAbwA+EykRvftsI71UD+U8ht3OvQKwCT6rlIM9oKF3vTjP1b1/Egk8BMtWPcP3
7TphAk49kj2+PG+/YT0Z44I8Lg/BvO/8Fz3Lmdq8M34+PbXAxrxrUQm9PXiAO3+agD0yqyU8nPPAvZIKPzyAO3A9UScbPWhQFr1e
ALs9fpxbPYUzBr6QaoY91phyPU98Yr28VaY9jYiyPLAbHT3fyuY9eV7fPLhuTLuCG2w9XI1KO83egDyjeLk8vUI9va5eCL1VUjc8
xtGZvbA4h71LoI89TfNdPRK0JL381P+9DvZDvsrlqT2DF9o9IPEkvLM0ET1GL3e9ZGmOvZzWYr1CXGc7hQrpO9v4273EIR09ikoE
vH5tLD0ushm9QMdlvUBWtzza4N08dSbMPB7EST1eHma9opCbvXRleLvcXQg9ZLJkOrgvKb3NVm+9GsqgPO3G0j00HcG9tjoRPjMO
rT1M6w496mUgvJI7Mj3zXLi99B3gvfoQdjwiZ8C8ApFHPeBJxL0pm+s9BjT4PcQZQTsjIku9vmilvQ7BYr2ufH89vLNZvTFawL26
PN895Nq3vMJR7j34EYo8uFl9vdkh+71rEzy9hhgrvhjBG74hqzW+cQ/Hvb83tL32b6W9a48xvkrw+70Q5fe97yDfvafxK73zpDK9
JvG6vIQlgD3zZw89uJWEvc7G7bsmPha9uKxLPXFAw7yrn5K9FmgFPpbcG73Q53M9i5NMu1KyR73JgMu8aWCAPcqxbT22P8s8OB8O
PVSg870cvvk7j1jTPU9bwbzeQ8+88juuPSmNbD1tTag9k2k5PB8qPbxHlo+8ypbtPTqBwr0hXC29E05xO+C7KL3Z79+8rWGIvZNR
Tb2AYUe9oCjrPCWIjLr4B7U9GQIjPL6XOLshvse9sVyFPFbrh73y46q9fretvPC6kj0qUxq9MCZCPW9lSL1ck8G8NnMtOUoUWz3o
vOu8JoQbviJEu72yN049fIujPN+Nsjwm2XO8MxEEvk45Vr2wBxe9HSfwvX2H0DzJHYg94a7Ku6m5HT37Bkc9putqPByp0b1sbgg+
cb+BPCn0o7y4D7W8BJSwvaDTwbyE6Mg8n2hKveXCdb3uu2q9wmNqPQgtDz7+qoi9WuKuvccHiD2ELua8Vualvaoaob2+rxu8ZEmg
vAnks72I3629FZp2vk0oKTnIoKO82iEzPTYcAb7AnpQ9iTWkPdpGtDzO87A9ihANvi8YvT2BozA8pLVvPchZGr0w5vM9AKoWPb09
fbysQJs8ftvdPLWKursMooQ9FZCJOwdAEb7lLzY8w41yvO3qNj20Ho68NT5+vaZmtL0f7gA8RUiivZz79736ILe6ocShvDnpxrqp
IoY9fNXKPJRk2D10m8K8pf3GPKBkbL0yI4Q9XNafPLSQOrzaw7y8cNWHPfpkhL1ngxc9znKxPegQwzzW4EY9UPiEvUIlKT3asko9
eYBOvBh/lryQJOA8GDzHPSKfWryDEYO8t+uPPVTyM7xrMiG9zTzzPVhVkLzXCZM9eDjfu8kpAb3vtNQ9ai/jPYBwZj3Lorq9n07x
vM9mnjysh18974AAPRiBij3VfVO8hCrbPQq1xTwYM4C8f57/vDiBar3NdHM81hqXvadhDb0FlkK8PdqIvUd/0Lu3RWu7Q/3hvMV6
hz1oYf482VwaPXaBPrzINbk9wAGCuzAnFr1t8TO9fpwUvTGjDb4QQwY9rAOZu4rdOjwICJ47Uv8aPJ7IGb3I8cq91VAGvY8/Hbyh
Cxu9bmqjPEEgBr3l/JE8rHd4O7XFHzyBqS89/k+TPMoXGj3trSW9NuEAPiMVmD03LpO8iEjjPKyY9rzsqC69Oe0RvtFplrykltu9
TvI0vaSkG74uRM89hxChPF3NIb1IERe9x6hRPdoXFzwC5FU9nvG5PfC7CT1WdPU8+cIFPnbOlj3kH6+8uJCnvRmeQ70ysBi94Ar2
ulWshrxjSee79/cQvZ2oED1xxFO+mmUcO/5UCLthIrm9/LSpvQMwzr0gg9E9FbcnPaCELjy9nZy88B0/vRl6Gjxi7+q9IiYAPpoh
Cj0t4HU9rLsWPWpFgL2K2fS9gblNvebvlL1YExk9peCqPGR1FjxPf8C9LK9RPWB6DDj0o4U9AuU4vuM2sb2yWeS8dN4Cvt5GNLwI
4wc9T0SYPeoptDwlgZW9SaSoPClxdz1xZhk9w/uxPTsY1TxebFo9eKTDPTq1G7zeO4g8FUthPXi4Hr14KEE5KZ2OPHOMCT1XPO68
MVq1PLhLLr6bsEG9wsRKvOMW4DwacJk9BWYHvozjwr2cAQG+BMPIvaxhar10MiE+Z7yovGYnVb7WXig+v8UzPfqmO73I4189vgLC
vbkhkrwqdzQ+uHLCveQvCL4lGdc8FbURvlPgKLyynwi+qeoIPrqCGz4OqzM+SMJBvc+oIDwCAhw9bN7/Pboc/Dvcugy+cm+UPcso
aT13N8295orzvbGpCj7sL3w9dk6evTUJoDvNXx69MYyDPRe417yzPzs9im81PUG+cr0qp469MBRePd4unL3sTRs+dlsyvbRoUbt4
lxG9tvN2PQYVp72tuzu9i/LdPcZyUzy7Yy092VV6PTSUtjzF/iY9j4UjvZAqsb1voa09NWwxvC1pH73Ac4i85RalPbu4izxr8c89
vJywPBj9ETtztzC8ct1pPGTSoj314oK7gcbpvem8/bwgARO9tIZHvAaGOL7uA507ojLRPXRsJD3JRAW+ZodsvLPCr72SL869dmJb
vGVOQ7uHp2k9fn7NvP7tHb4UIYE9HARLPHh8pT3hX468EkgIPToXH73zz5g9cM78vDBsNz6A4Fa91F0+vYmrij07v6I90xOVu5Uo
kL2tX9+8mpLJuzdjiz275cm8EUrQu8E/hL2E1xs77t0rPW7qgj3N0Nk9aCTIvBUdFD2WKbc8G7cTPa50f70oA+K9LKM1vSaxAD1F
fY+8VVf5PbSgib0Flmi92fASPQrD/T2R+MO9eES4vCxtL7wwE9Q944FcvYY7pbuZxRO9LMKUvTuZkju5TVO6JL6ROslDtL1eAoa8
CtJRPfiYwr1rC6W9dtR5vGusc7zPqTA9sFGKPehfyb3IfYO9TrGUuxjLyrxNr6U9PrZJPheg3j0UG+Y9U1iQve9dj7w2tf+6Ql7c
PfJ7Mz1hx4M87iBTvb0NNz2XpY+9tceGvMXmmD2ZI5890oZXPeDQK73Ob3Y9HCiGvdwZQT1SLhK7FNoNvcJs77vap849LmYvPQua
BDxk2wO+NVxLvYKDNDxGLm07Evo4Pauji7yGcks9eGECPc3WiLxvNTO9wbQlPH1tqDz/loW8vo6UvQWu4DsjTZ+9vf56vVvaiTvn
bT29eM++vRL8jL3Xfo28tVh4PVXyaT0DLYY80oDCvBZwjDsVYCe9l0B7PNg6GT178ta9MkEpPRBFNj1aJa892EjMPXIu8TzmTDG8
3RJuPdp+W72XlPU9ctCAvb7Nm7zEUc09l/0RvaJWd71U9X29srrUPYQ9Aj1zRZ+8TguuvMSUgL1amzk+TPsxPHQ3f71HJMQ9BWnB
PQ0n6by1Jg49OIl4vYpPp7zUVKe85Ymnvch+ab1cDA29lmTxvNQT/jy3SaS9Qs7APYQcyD2Imnq9KUyXvOugBb3hk7A9qtYlvV2m
Fb7hL2U9OtauvGyTiz3R0Rm8uc3xOha1CD0WNIG9auAWPYy79b2pgmi9mXXyvZbCED73Chm80sSNu8ZUkL3WJUk721BnPS37JLx/
ogM+YhobPSX9U7vKUOo9fm1+vlVLCD0/iqy79uEgvISXED0Q8xm9Z1ZWPbd1hLxpaIC9SquMPH/cMT1JjQe9UgUnPZSVezrnwgO+
ybeLPQnGqjyGlPw86kMMvcNZH7581Qo+R3bIvR+plb3CrpA7TRTtPSK3Qj0ZQIM8y+jqPVHX8bzSvwk94GKPvTbsArxgsqC9eK6H
PWJ8Xb10/uU9R3SdPVTYZr2MIlw9cxuxPG4Olb1ICoq9cUyAPSIp0b1cYfU7nZ3HvfZLT7373Zo8IO+HPQI7Fj3Bs8m814qMvPK2
hb0lpFq99kfdPN8EMr1FgEW9Yh6aPfSPIb6E/pg8mArOPRwugLxXZsg937J1PQD5YD04Zow9CY+DvRK9JrwoceQ9L/SovcrLQL2O
QAu9HC8nueML6zwyheY8q0KwvQmyf71EJXK9NF6NPRmy571fqVe8Va05PkSgcT0DLp+9HNBfvGRhijt+cYG+P64JPBedqzz4VWs9
EXikO7fIlD1TD9S9TDFVPTtFXj1EFQ2+LjtOvS6eoL3FssK9O2AoPSo6Kr0F9XQ9HdYqvW4/zL1m2z29XLUBvWwMmj22NNO6guXA
ObfuhL2crEw9tiJQvS8zDL7h8Li8B3xnPdYGKj0a1mI8T/KEvdsLkzx24sI8cTAbPX+N7jyIcHg8fGQovWf2uTyExw68CrzZu1WT
2z3Mjxk9SvoSPe9DTj1ogNS5CWYsPa8cTD2qYzI9lFK2vQ/Y9L1aBEK9Buw8vfflcz2ssbm924ADPKY/Db2IMKw7lKl9vfTA8b1i
2Eu9RvK9vf5tlT0vYFE9mEWGvdaOUbwC5Qw96sCxPKi6gD3+yvq8LkYGvp8qNb4FCom9kGGjvUDKVb7zLf28OQ6hPWBJE701RAY+
KuPsPQS/1rz2vD+9rbiXvQznyb0xWI09D7mEvF/pUbzKwJi8Bq4QvKIyDLreZ5I9arapvL+dIL5YGQm+uosPPmv07b0gQ6E8PCHL
vRhfrr39xaq7PiyvvNEjtr2+3AK9Da2WvWwmob0nx6k8SQZVPjRTfL0hMfc8os0ivRvNTry0orq7ILrEPK6lODtlj129IFavuwtK
7rxWL++7Obu5PWCQKL6NoRk+y3SMPZZ4DTyWvIg8gTZOPXbfp71FmxG+hOSQvUSpE759M7C89CevvXV2Ej4s6Tc9MKzMvTv3Ij65
9y09UFhMvHaxpL3FsYS7xTiSvOw8nTx/PVW8wUSdvQNUKT3mVEa9F/ZkPehb7705zxS9CYOZveVY4L2HWSK9iPabvKIlRzwGvKe9
+1G4PAz4sb1InLU9PyB7PTLzmL1OoYS9v8kKvaMpXD10YTI9w2MwvI/mOD2JxgU9f7PbPfcH5z32umc8ktqtvY4K0j0KpXq8ogcu
Pbknr72Ezye9DYENvhgS6L0DX9y9uER3vYr6kr3Kz1e9X4eavBr58Dub6ta96e1BPfcy4j1h88K9/zhZPXrOzj0lhy07cOqpPObQ
lz2jNsI9GuKuPNGl6Dyo1MW9gvqkPJtGez09o9a77BEFvnqEjT01gBG+UUt+vUo8hrwwf+O9WiUhPtvuXb347oE9J60PvZP0yTzR
yXm+uX8LvbLPxryco469QHk8PS5+r70gYt+9oTZVvG4Ga7wi6Pu9juYavie8tr317GM8fCw/vd+z0z1iJi+8DrikvSLVC76gA+o8
5pTMvakYKLzjzwK+hNSZvR+gOj0EN52+0m3cO4eJAT67IM28bQXIvZKO7juwpc28oqa9PMwMfb1dCq28P+o+ve0agTrTQT69jX42
PUsH1b0hLpQ9b3MWvVLvBT1wSHa7hSmcvatGlD3YHfy9ckUAviTgXT0szNU9RCw1vOXpTr1wJLY9LVSfvX/HIT42xsM9WSDPvOKd
2LsEaxc9S4+BPbS+I770OQk9uWkYvi0n0L0UNWO9u50nvkMOUD03uGm9rh46vYxI4jwhS5Q9qJRwvHmuR7xK5w6+XtuUvUfnTL4b
06S8VZPjOzJ7x73qDkK9JTefuk3dp71MOGG9KhTovZTLhr2a5949CdnJPfrv8L3JFhg+Cxi8vKhYhr2kY0Y8xGPePOw1gb7Ucts9
T1OEPeqBzbq795A7wSgDvrgtzj29zvc8BWtlvII6yrxcfIo8fH5evcneED5kpUu9KWrmvc9ASL5pzYC9iBrGvfCjED1EtF69FH4b
PdHVhD0yXiS95RrzvHKgYL3PE0I9/RD2PMrmSL3Wjqk9Z7hMvewbuLzw8VQ9IAu/vFZVCL6KYTG8nQaYPTMxfD1C0eU8nSLJvSqx
rT2FMME97J2IPdXe+TwwsYs9NxXkPDE/XD2RVr67dBiQPT29yL3PJbo8e/8Mvg3lzj2h1949xSTlPE2DR7ztZi29nV9QO5jroLz0
ymM9pdxHPVMMo71RN4a9QLJ3PR/i07u8nmI8feA0PDaoTz1i4xE+sBocvc9Qkr2Y9+a9SPQbvoWQgLwyC7w7oPqnPEa4Vb78fNq8
21swPWn7CD1I3025LxglPSYV5j1V9jw9lbo9PdfwYL0bDQe7tBHQvSU12ryo9T47IZjRu3Nu+7zJo848lZJTvWffQj3t0+S8bCvV
vDDTsLwfB4e9VTRYPJt5Ej3E5fO8nDE7PeAgJj3/Kda8lBY0Peg15LxJWgy9UNcnPZqsCDzADsk5FPmXvfkoQz1cAcw86I04vn+p
nL1WF/y9SYCqvMYD3r3CTla9LnSLvNTKoDy3+gs9hBDGPfqydLseVJM9yCEbPcrLGT4oTM49/AhgPP643jxl43o9QqezvSum4b1x
26i92hIQvlzwUr28pKW9V4RLvkQ6/Dvcs968jl0LvZQYRz3yOuw82FK+PCBpxT2jRTu9S4XYvaVztbuwcYC9ZQYqvIbVH72T4Iq9
YKdHvhANmjxoIAy+tz4VPludCb0stxY+VYskvaPoMr1kIVi9DwMwvaFZ2DwB09Y7baMHvfKHfD224BM++eKgvuswHb1HddU6UdxO
ugZTzDyxaoI8+r6kPQnDGT6ZNCy9aygDPXTNqr1E3Sc+vaOEPWg/GjoWVhy925dBPenUFr7xvNe9MFITPYwOPT2/WNy8w1OwvVMr
vD1raIc9kH7yvdLHib2Odhm9ZtO7vVSHB75ZCdQ9Mz2ZvaLR7r2Y04G9MkoLPVqEBz3wAze9zi2+vcCtgb52Mwi+PlcAvBUq572J
Xee9zVvGvaoUib2PXTe+khghvr3eeTz/bPq8olzmPQBVJj7m26O9OsSwPaZyJz6wyYS8KwUCvYWnzjxzdPg7XxOQvJOc4L3SdBs+
OGOMvRvTbTy5IqQ7C1qHvrIOkD3U/BI+5douvoDmBT3Ai5Q8lll2vabATbzY1Ii9a+DLvfpXfTv3JW09GF0YPSDOsb3yDVw9+sX0
vfhU7bwziEc9RWvfvX0KsbzxTJe96V82vHLfNL0TGds8RkgzPK4Ppbx9apk9//McO33k4L0yOic9CXasPSDGu7woPte8pMucPAwc
P72UAnW8XuGOvRgHvb1+PUg8n+YQPbardbwQsjg9ve0JPrieYr2oXJY8QojQvZ49hz0J9pm9rBjWPQ49PT29wvQ7T0gEvElHCb4E
S9M954zQPFHiAT58utw8hloZPdLsaT2wPN68PsC8vXBBoL3q56e9HrMhPmXzOryxpSC9uetXPL3bV7yB8La8YhG4PPxSEz5ypJa9
8pSQvJLuCD0vezM8PAXJvRD6F7jM70S9UVeDvbijjDxih7C9x7ruPXS6Djy6g749Uq5BPZU/gzxKQiY6gZHnPHOXTT3q9xm9FRE2
vSC6+L2SMTc+mKIsucrKS7okL9u8vEtRPR+S0jzo6Rs97p0ZPjCh6T2wspA9lWioPYTTiTyFbmU8FJUVvcablL1OeIM8VKZzOwXQ
jL04/Xa9vOtIvlw2wj0DRt+9Ux+nvoQNNT33l4K9V6BTvUap072g0Aa9MQmxvKixmz0aUSs9slFoPdqgdLyIWws9j0yovWCnTbqf
D5K9LD6TPXHaU71zS708cIiZvQ4ABbzLTLO9jENJPWXQtzzzpxO82lpvPS2TEzsHF2E9MFSBPfyNuz0fiuY8DCcbvR6mpr3THGc9
9btavB+/JLx6weC6t0nfvAZuxL2wyCS9udK1O91LZD2PkNm6+U9TvPVLWDyekM28MpZ4O4wV87zjn309PUm9vD/Zhr1tvki9BTfJ
PMAL0b3mKQA+PKdovWEaAj5wASK+z5ZDPKwm5zzjUac8/BMEvgmUpb2lRCm8GJGaPc6wKb1iHcK9RPC/vKpguD2OfaA8y9crPe9O
JjubT5E9J2/2PSPtYj2xPxg9fnMEvc4UQT0hHuG98BPIPJQFXz0q8Ko8QvGFPL7+AD1kE+69JPpBvBn1tTzp85w9XXsdPZK3pj39
Ihq9xqTAvUYgZj2XCZm8ZGoyPcNlEr1MXso8lsHZvBaGNL1LkuY8ChORPS6ZDjst/3a95S32vK575zz7qgW9aEpsPbtsJD2EFxy9
S1dqPTZCqb0HY148fpOyvekbbj2EKt49HzLhvSYuk70LfU69cCWcvFCAwro090G9U0kLvoQLa75TGbK8+Ac+PTgFDb4FW+O9aYRF
Pv4EKD1At4+9ftSoPY0/zzy/8P29R7k0vWyinD3IEYY7YpwDu8i21DywqRM8YRr2vPADsTzNuts9L3abPSYEiruGtyk9gitpvfyp
izwDbp49P/KnPFyQQb0RChW+NXsYvQ5KJj6wGp68+IVGvpYfPr0OBj08sd+1PCBBHj3Yzd493MEgvEjsjjxjk5O87oA5PAPckbxB
7is9kmFWvTiler37Y7k91DY/uz6+BL5HGZi88sXVvAZqQ73GVBm9QNUTvqBEIj6px5i9A2rfvO/Fr7z+m769IhpTvcVdeDzC8sK8
MoZpO8oPML1mGaK9BVJgPDxXAL4l5JQ8x7e6vP8qjLuHNqI7ElyWvXijjT0oY+q8SEeBvHyvlb1HN2e93Zy8vMSe1z2wYow6DsC5
vHCCfT3gT6698yqmPKb9vb0iVju6Yvs0PWuPjD0lXm+8M84IPYi7kL1t+uS8XmZIPZT02r2APmI9g8AKPsO3/7xScFQ8eLAgPqCb
gb0Q4S48GKUMPha59r3Jw+w76WiKvXcFKr4M/Ys9eULOvL81Xzz65zW9gQPCPXZyB75f1Eg9sKV6PDi4Ar1750C9wWigvZZwmL0B
N1W9vn14PfWw8r1ei+M9Mli1vJyUmzwsfT09fwB9PSi1ND2IR0c9H0gZvXKLRTxkxWq9ELQmvV7NKD3mZcg8HMUAO/QsWD2gaS2+
GDq7Pbn4er21Lws9zVEzOi7Dm7vcaru8ojUNvgvh971vOMO987vNPVNbWT1V2mE9YoGXPdyhuz3ABGS9aJbLvYVcoT1eJIa9WXoG
vVnCrT08UKg9dOmUva49R71i6IG9HiU1Pa5NuD1EI/+6aIhMPZrezr1zI509mpptvbfZhLwOV8u9U0Ivvjh2QL5o7Sa9gdBzPTyX
Cbwc/t28Ih+lPc+IkLzE6Iu8orONPZye4zwtIdC8YeCWvMcqYrw251w9hA1tvR4Str3ssca7Mo3UvIARDT2YpGW94+cCPSLthTuc
4uU9t5aavdqHc70SCwU9PHSNvaZlpj1I7wk9hO+CPU3qszx4XZK7AJ8vPq3Vfb1aKy27YX/yvFURbrzuOPg8AHYwPLfU87wFWL+8
34suPBb577yNkH49z1riPTtlx7xRIxs9Dj8FPuyroTyka1c9pSGNPeqoV75Fzzu+0lKaOxR8OT2xMcA9ZHkfPQfuQTunK0q9kGjh
uNJkuz19RQI+JREZvs+EaL1Fwd69DIoiPY+ACj2CiCU89oV8vTrYgzwd4HO8OjXuvZ/+nb3IaWW7rL4ovWzfrb2E8RK82otrvOd4
Gz3dato7frw1vtwSFb7HwF6+Fn6hvCJo6r2rQMA94uMlPHrifzs0Phi+RTKTPCyIP7uFr629OJjFutJ21D02WZi85tQPPjOX3b32
ujs9h8mOvEeA6Dw7dwa+FeeqvG595Lw7Rti6Q9rIPQs30Tw9GrM9KOBnvBWXGj1gmYy9oXIwPX1GFTzn42S95GQpO3GJ1702KD68
dM9xvDqaL7wZ0QW+VaafPfhKgL0LaJy7A02pPLtivr1EbhO9oJWLtw62IT0pOia+oYyDvYLtFD1ec1a78JdDPsBPrLyP02w9yexp
PUF+5rt7kww+9KUZPX65abzUJMI8vX4FOzQzEb6Iiek935WevJi9Jr7bC9Y9vPf+vE44G74Agie2UL0Nvs7L2DzGdlY9P3AIvaAj
nTyfrMe8ACqgvewIBjxwX5m9Bu1+PRQiHz3uqrY9yHETvSzPmLzaseC8YP2FPceq0jwbqwI9WTPtvDQoKD0WXO68+fS2vImJa72j
u/a8KOXVvfKNQj7gIna984K+PBjrjr0E3H+9Ji+1vGACGj1zcP88XZOyO2Xsyr34Yag9yp5aPUtXkz1vJcy9T4glvZ8ffj0Y5T28
qhqqvWplCr32viA9WiIvPVtX/Tr+t4g7TDyGvWyiirxq2Hm7xXkGvbi/XjwDSTC8KrwivdmMg73aI9c8oYevvQ6jYb24fGC85PJk
PXjfMD0xkgm8I4/VvHFc0Ly46tS9J3LDPe3JDLxwxx6+uc89vfwt971tzgi819J+O0pVub3GFye9MZAxva00LL1lFAg7+ozqPUwa
7TwyoAU9BECJvZCjZrle3Uq9C/8/PWp0j73CZMA6qh55vddfhz3pwy49ceSIPVlGLjs60sa9F3qjO11ZFDzzu2Q9PzoKvbda0z2M
c349ONPhvcJ+kj04Gbi7bnTCvYKLZ70ECWi9F7QAPPb0Pj2S6+m8m6eGvCLTP739lTk94EHjvD84YT3agMw83iptPfqnIjwr9JE8
tsC6vHuugj1E0y65IDWavMF9mL2ST0S9NHTnvIDGur3wNrM8bDW+vZTDKj7lA6K9UdarvbPHb7zWbfQ9LnElvXSMirvgeJM7VawJ
PbhILzsaVZ69MUmYPUTuTb3Yqgw+wtrNvLNsX7753YE9dNJSvc52yb0SvMS922FdvXQi+7pAizO9GGXSPSGEb7wT1os9amhevZtQ
ED14oRy8T7vjOzwfaj0gJMs9XwCjPf5oQLw7Klw9ECPTvHWiNrz94Sq9kCwIPEbftD3ZHca9ONaKPaMkOz2yIlu8/AiLPdc0871G
3nY9uuH4uz84hT2kV/+7FmgxvVd5u7zDSHI8GmmmO6SsgD0pgQo97Fd7vdiGWD0vbFy9aqJhvX3BL73jFVW947HMvbehJDzk6bw8
VTKluxYOg71DMIC94qaYPbFfnr3+4Zk9IGntvZ1JeburBzC8UJz1PFlXCj06R6Y9UFxfPQrDbbyc5TS8JuazPGIHZz3gZxs9fXx7
vc4ribx/9/+9UwKzvB12nTuE6O47jZd0PaIWED3ySeG6A0eMPHkE5z1W4Vq99WdTvYdrJz2Epx28me+zvepfsrxGbaC9ctbwvMLO
wj1t8Is9Y0KJPZTdOL2KZYY7YMnhva+3IL0QAks8zd9qvUWIZr02iNK8JCB6vY6WkL0G/lS8fbF7PU6w/Txy/QY+U+UYPPZsfz23
sJI9bPZKO0JIHz7VSe099ZGpvWm2Qb216Qi97M8APsL2cD1048G8N1m0vUXLIr0S6TW9yAIvvQ8SRL1qq5S8wP3tPOBEdDvSfQG8
guTGPIFyjbtB1nI9yPaNPZ8FG71H7q48j/82PK0OHr3KjPE9/oMdveLXozsNOaK9/OPNPRmavjtuUow9vxdCvN3q8T24A9s8kpUC
Pe9LsT20TCO7FWbnPdZPLz70Ma67NryaOpKU5D3xKcY85Z7cPfd/AT7wu3M7Y80Rvb0Birztoce93WmCPQFMxDwQeae9IBCAPSLQ
hLxU97M9cx/5Pfi6e7wWqMA9Vs7LPYhMbD3iVCe9H2g1PfI247xKlxE+GveFvSxYZj1Uf3s8IedQvSKKFL7UCBm9EdGOPSQp6L0g
3MG9qkkZvjPhz7zN3Qo+yvDjPeZpNr2OLrC8RXQePfAx47yAbNG9UvDpvLLNlD16+QM9td5iuwetur3EqB68FzomvcQSSLte+Q09
nNN4vaL7OLymby292KPNPEn5Xrw7naa91GKnvbl7irxniIe7uB1/PdyOfzw+r3+9j70oPSasTz2oYaO9EDqyPcrLnb3Y5x++HgEU
Pv6/HT2nCwK9F6tuvMhZYr0Vb2G9cxFAPOQDXTwEopY9uWzxPW8Hq7xNUIA9VmLSPP5wYb1iAXg9vpV9vfqsojx7e+C8XArdPVY+
KD2C7oa95tZ1PfGkKT0NoYU9Jb+xPN8oKTxtLMo9nNc+vd4ZeT28FUk9zEoDPdxcI75wX7k8g9YePUo8i73iG6k9VKHFvMTy8r36
uSe9Pg0nvVmuy731/BS87JC4vWQcFb6i/Xk9r6sHPBAkBT5WSOe7jRDTvMqW17wcRDW8Z4gqPQ47Kj27dLa960R9PE+ryj0ExT28
HA8Hvj0WyL0gBSK+Y0YEvmQ9gb6hVsS9noOyva4IeTyrSKM9zu7FvcShBb7gHM29KhYhvNAybr3U7sG8JCsxvYtQA70DKxG9uoyk
PVTcgz0cJF49Iu96vB2hgrwFa9a9ftP0PLpRjT3O/8k8Zqy/vLzHijxDfcE9LHYiPYke5D1XCL+7MbSPPAO7wD25SKE9im4ovfUJ
5jusTWq7rPrmvFeXrD2cL7G6BnXsvUHK2j3NIJm8WfObPfe0cT07uzU9lRx+vJIVaz0Rqas8sv1GPRYZJL2uS6e85UBCvg6uSDw9
IiG+OJYkPVomwL2udzI94YarvZMJVj0tuK69ScWFPaAKgD0YlG49yoWmPWE4Rb1JVTI+20IovXZvDD3rYme9khHZPK4MPT3iHRA+
6tSbvar9wLs7Omm9yArDvPXMaDvEO1o8+U+IPcCuSL1+KBI95rY3PDrxNb0RYiq9LaeyPKVdG70NHTA6csIKvg67KL3W8yU+L9Ce
PdqEND10X+U9+fmtPERgpb04GOc8D1rNu0CsPzvgWKE9j5zJPGTQND1OFWy9ySZ7PJwyf7zZ8g699731Orkf6rya0vK7WKQtPMkU
Czy/4LM9/DtoPYJnSj3BHu47dj/vOwocjT3fP489shbCPUqHjD1I1Og92pO9PYs78j0TMck9oKe4PfWWLL2T1CW9g/BgPU4zSzzD
ONu8gLOSPWkfg71C4sc9EGLMvNO4t71uSkO9ZD71PCyphLrGitS9Qv9PvXVxDj2IJZI9f7F4vQ6vNDsWxeO75y3kPI+XwbteV7E9
hLlbPZqUIb1ziJM9sBZHOyY5Vj1xlBA+j+PXuyec7DxI7i88BqWHvcLlybx0J5o8yDUVvp8loj0/7fI7MoEyvS4RHr0Kzdw91jSP
vT2F2Tw173A96A+vPFjDqTl6t2C9vN5Vu7QijT22bva9T1CIvSNyizzpSKm95njYPGOvCz1e4cw9QnKHvJY1K7w9Jag9nXqAPc1L
Rr0BpHe9vQthPWKVQr7DpjY9+rswPOinHL4Kx/m9it8APaY+GL5eWs+9XLUHvad5zTukGhg8TLu1PbjJ9DwTPa88unqaPfIl6j06
cR08jAMRveBEEL2f/4w9WgUcvV3fMD2KQ3G9aHJlvYXiv7v6kdE85lT1PbQLuz029Wm7+4DxPTN+Ab17Yhi9IIvhvZFm0rwJ4ci9
0aNIvZbHYL6uOk8+UspCPclRAz0ptXU9LrHMPWjDLz5cHTQ838J7PZsHwrx8f6O9Le+PPNb9Ez0swiS9e8AwvewQLj1sFrK9+D87
va4LHj6TuMW9drlYPUzMBD6IaGG92BYGPVC5GTy0syM9uzoJPSZ6Ij04OQU9ZVKAvfTUDz22fsE9h6TsvaFW8Tv+Z7k8UVTLPOX/
Nj2gKqY9gbqzvVZOvr0l45o9CS7mPdklSD0/27g9fpSfPfd2Ej2y2Iq9y6EyvGWkNT3Yz+E9iM+QvGpR2LsadLm86JcQPvpKfby9
VGM9RPO4PZ/curw3mOy9Z+2TO0Azv7xrro+5IOlPPlPhhbqfgqU9m36yvY631z1fzO45SAc8PIIsvjuTOkC8GIIDvVoKjzr8ga29
UP3FPXPOCT0F1bw9IQojvWiAtTygdsA9fficPb5nRz27GYI99tdxPT21hD2EVrs9wJgxvfUwDb2KW0s8QqV8PMpbrL1WE+67/GOj
PVLzGL2Cjdi89n3IuYAQsbxSZKA9qeLpPawGmT2aF7E9Zrq3va1kcD0cOz89tI6jvXouHb09Tbq6D4+gPMsSpjxckRU9+VcSvf5n
hLyhgjI8OtFxPcmQwzt2q3E9J1kWPiy1Crsu4SY9GGzWPJzcV75GcjI7mjXlvJn5HT3WrAa+Ioe6PXQ1Eb4P0Ji9NKLXvQYewb35
z8g8KZYDvI4+MLzCsyS+17HHPOO80LzdM/w8K59uvbyZjD0uUYG9tIezvdrCkrxVlQe8C30Pvaa0pD3EXL89FAJxvR7CTz3g8hu+
e5YdPbx+tLwPboc98js0PYq7Kr7Grx49vfiUPa3prr2W6lw7phI9vJzCGL7xyWq++pjRvYgOWb2YOkk9G3qIu248sb14LOo8q+0j
PcQBmr36NPQ75LMPvsdnxz0i1EI9AKA8PVhpJzy5Dzk8+6+IPQ2n+j2chbc9VuEkvbAaXL36vcK8fIQPvvzCiD3TgHu9LUEHvrJS
IDwHaQC+kfbJPR377ru25SC9zUwtvdnvPT17Kjo+KTmPPdxyR7y5yJi8nBOVvWnOiTzMlpa9zEizvede7j0eqZC9puIJPo+1ybwD
VLc6MgFOvJwzbb3ZBYs8OydAvQag672gJoW95HLbvS7kAb7+Ry88V9yJvZJGSz3FQzQ9vg2RvdOcWj4dehU8p7X7vZtZbz2C/4k9
iRLrvauXob0CjVW9/ltnvORtzD2VSqU9g8sgvaStqz1spLq9JlJrPTzhFb3H8/O6lK3mvRstqD38tZG78PT/vHkl9738pqw8n3Kl
PVmY47segjG9lzGtuc4MLD3KsHg9nKX1vHjnJz0jGcK9RvtUvWUKIz5hihQ9RCdzPKSeOb64ZpE9HES+PZo3hD3CgFO8bElMPDa9
Pr0+ta49HuqtvYBw8bxO9X+9JVoRvGxrLT0hvR084C/FPdk4LbzxVh69yStZvSriNrpYpdm9+Ctjvbj6mryeJ4C80BZNPcA9Ob1u
jeO9LJEXPhO0lT1kRKS9cCA2vpR42T27Bgu6i0mkvabBNL5mAC8+ZpviPYvYJ71ahsy9MPgDPiV0mTy4ek29MumiPUSU/L3/vzO+
wDjfPFWHDr646Xi9skbsvBWELj4S2UI9FMX4vKDmproogP895XD5vKHORz3SgHE9c+/VvW4+u7wG5o89A4yiPb5647yTatW8kEfL
PODCeb1RSde9QEdwPdFtrbwarz68aujUPN4btz3aGqU9wx+9vcF6+DwPQo68UljwvIyJtz28SIG8GK6fvFTAdT1gOCq+xTSuOwN9
Ob14ESg9mJ8LPS/P4bxA9SG9DBMLPZN9M75apue9zP+KvXFXlbyqwYK6PgmDvapZVbyvef+83cHzPdZ4cr06ba67js08va8TbL1f
WPE8/4GIPIoS/rwWjJ481W8SvrCHTr0UdtS8oKCavb0gzrysU629GFIXu++HHr4Qvcm8bKzGvXvL/DxGWz49HUyRPbxIBTozgNG8
MQAWvXxwUr0LcoC8uRNUvdAJez0LRYA9tieMPV0GDb2arIi9t4SvvSEYRr3sqhi+NRDLvSZhrj0IFrw8uAevPLMXxjznMJY9TjD+
PShyuD09+Ya88djKvPF90zy+6hA7w9Q2PTMYUz0SNy49lyQKvU0ZAb163n09PqoXPtKUWD01Lhg9XCVNPJ229zsSfA68npbPvOQ+
Dj5gEg++LAshvcaFCrxF1G89gpIWvTN1Nj3tgfa9u64Jvtuwjr0qlYK9ltM6vapmkL0gRt688jqDvYcluLwoV+y9Or8MvWDR0zuI
evy9JCBgvOO1Gz4u/gs+DZp7vLkSmrx3m6S9AibIvB91Ub0qGha94DZYvga/wz0W0BS+6saOPc03Dj2VYqY9k2xpPuakZr3AVxS+
HuMFvcjBGT1i8qs8sGqFPWzBCT2TtHs9bhkvvYbwGr46Taq9jzSsvS7Iojw6jy693C7JPBBDpj2MeRa9/tUevY0EKj2rR449pXHS
Pagvl7w13629+jObO+PlirxmVEw9zssbPs4fp7y+6yq9dCjXPZWKg71A1vm9OlHHPRhRPz3S5FS+pgqdPR0xxD05STA93kiNO0ai
RDyy9Es94s9WPLXoYT1T3ZM9sbo9vE6h8r17s6o9cyQyvffPgj06/5s8GAQSvkh/vrtaabE8vCY4vQulRj3o7TM9HdATvmptzTuO
iYW9qrSSvceTKj5f4a89Mrx7vOyblL3MamQ9yh5AvOn/B71y+XS9jNTUuxCfEbyLL7M8mPF9vXYt07sr68i97tMDPo3LCbySsII9
jeb4uxCSt7wys7i9jp7RPMZCkr1KpZg9tH2ovZrmX71Cspe9HJ8XvTq8Dr3AsTU9xgd7PaxjdLwOWle86iGwPUi9LLoyzCq92IBS
vYw/ljx9gKe8HsSkvFJqQr0Ed7c9iFyPvbSimTzaL1Q93KQEvk0+Ej0u+Ym6QLKJPEqqs71OUKi9RD0PvWxCs72Vsce80ASevWjl
Rz3rM7y9J1sNPZjJBT0x9bI8RZNNvU4tRzwR4rK9Ch7wvTSl7b1Oa7C9AJukPUfCmb2uFw6+DHjLPQA8xzwWlxy9LJgQvp97E71A
WCE9EYmVPO6bxjzNIvW7HCEbvtFKWbrfiW29qjWcvCr2DL32fKC9tiV7Pds1k70lFbK9JPNCvSghxT1s4gc+TOwGvoQsyT3gS849
DkkYPIdFt7vy+Lc9n2eJPV9cQT1BDIG8EnuPPZKthTzmAQy9PjqSPbAhgj2y/9+8mhTAvQDQNL1gHcW8j3fEvUCjID0JZNY9U/yi
vbaLebyt8Cw8vEvvve7yaz2D7xu86wWsPWuckzzQCBa979F3PFZ3OzydRte8RaiLOxhRir1aZf29L1bYvDhtoLy6oBS9PxNJvVjH
YrwlfmY9JoLOveHcB73EpX68muYOvgR+tr1YQri8ZHiQPcpkBj7r+gy+Wwo2vo2CCj09zsA8kWkpvZnYJj01aR078NHsvT9MO7vc
7r69/J5ivaCmnzyC+yy8HQKfPfRsoryTpPs8WkUMPb4wWT1u/CC8lgzpvENJur3Ny/W9R7UqvDLO2r03F3+8D9InPc5HvbtWVaS9
petdPesfWj2RvGE9vCOivS7ieT75K4U9Tm4lPfxjUz1KLi29ASkuvESFIry+W0+84Y70vDJILL22hac647h4vDXiKr3Xzog9u1SA
vYxYzz0cCwA+TNQbOp7xlrz3IzG+/wiAPiINj73PQNG9lJSzPJsB7L1XJmg8Vt7DPSB/nDtQApY9s5uhO/+Zgr24lno7vzLOvPgN
vjo28sy8gWnBvFSwIT0zfBa8bjiDvK5liD3KhoU9hdWYOzO+bj1Mcoa7qBelvYD8qj3C9xK9v5h8vaBai72GYdA8yYmKPPimzD0I
R4o9j1SfPZM/Tr2IlSS+mMBbvTK9GD5tGkO7tMKMPGvdc73sBjU8dA9QvSzXnr14OqO9upkEPqqRgb2iNeO994t3vG26sbz9XBM9
I/QRPiNetD30aK29Tv40vVyZaTwL/r28g9agvMuaFD2e7g+9gW+GvFuAKzxifzK+AC3EPawFWzzoV029hA+WPQORdLu1d3M94kFD
vEBFErwwboM81kOBvaM6hD2QFiw9rBtRvUnysz1Xyao7pe7YvTJr3DzoKig9/sR+PLMkmr3iVfG9SJ4lvk59grxPvhm9qbkBPrmm
rb1JIYo8lNpYvLQPnr0IAEm9jjjcPc6ZHD4jfqo97M5CO9rm8TxijJu9uJ38vFzkwD2NXc29QOK5PRX0Kb7wn8m9daMkvnR4Sb6x
D707QUsJu5IxoTxavIm97zq8vBudI7zuG409ys8aPWo4szzCIBw+rfSfugUPcr0nKOg8Gh2RO6ZOkj2n+hE+RDmvPanjKj37vZc9
IXvUvaUAEjwCeII9oLmhPR1TCb2Boy49svvZvcAEo7titJG9c4dYPbN/p7xgkEA5y/mRvWBB5T2W2dc9BA0mPKOtRD1sNzu9VmJB
vWSBpLssEEA98+WSPKUOaDx7Xv27FsX7O8I5Er3oKYm9EFCovJcrcbx6zGq9cgm3vOQfHL4eckQ9ggz/PShV+T1tcSe9+oevvdI2
9L3hQ6S9vjXoPW9Qhr2uJvW95b4oPkDKQb2Tfak9fDiBPaHvD73TkK29bJ66PSRo/73PHhO9nGObve8n0LxnENq8XCW/u5LUdD2s
i9q9zeUmvtpB0T10hME9ssqkvSHdej3op5I9vkIcviqZkD33ZBi8MJURvcxd6b3S0NO9gwpevM2VirxqmPK9iM+PvWfIlDxFp+o8
+zbsPCTecT2Scic80Q5qPQ2kLr2xrRQ9gHH/PDHh8bzstVe8/bavvD29AjzaI/Y9vu0yvc3ywT3Q4JW980CmvLeR/7yAfZw7ReeB
ve2Gaz0sPwu99rKquqTnJj0JUKo9kNFNvp7BKr5ZojI8wKMnvjgSh70RXIY8M+gGPtzzNz3zS1E+SfaMvQLhmz28GU49hfaZvbdy
Az2S/0s+XwpaPdDT27xAftC8Asfku/Jw+b0zbqO96wzyu8rf2bun+om9sj6+vMOi1DwC0bg9EhKCPY+F0TxqJng8gKchPpA/kz2F
i3I9bBm9PBYtDDwEw/I7U2eSvO6jq71rbmS9cawgvRnm4DyljRi9brVIPUQ0Rr0JWum7dTWnvZDVyjwXcLq9YO5GvIojIT1SA4e9
GgTousRwsTzX0V48PhsDPCp2Az3Hp3S9NRghPXxPf74vOde7PDKPPQ+VrDwQn6M9vLrmPZwkuD3geIM9yrBNPKqLCD6RB7u8NWSA
vV/scz1Wz8o9TIWePSWRrDvJYa+8IvI1PWXhvjtplIm8tq6UPajArD1fJxc9lZ/9vOqN8bzo+oa8d9W4PQYjqT2F0M+9iELRvV1H
ar2c5ri9OlkFvjg+sb1ucZu9I3vBvSoQnr0WkfO93WbvvGGZFT0SsV49+CetvEnpCT0LIiC8Gx7PPejpwj0MNRA9v66WPWet4jt0
zye9VIUwvj/YJ71oKIm9fxH1vSvczr0Mrnm9AFLPPDxOFz3jc5m7mGXCPZZ44jzsPz29i5jHvIH4hr23K5G9ciMxvn2WX70Q9bs8
DGHevTMQ4r26c8C8QgHVulRTCzxuRlu+0x3TvCNWDr0ebye9KLwzPXnmXT014Ve73O1MvY3nRr4qoc47lcH3PGit/bydDJE8OYqj
vZ5Coj1oIaW9YtbEvCbr2rwyBD89NjENvkQFwb3XjL+854BYvYZstrwnum69vj4rvXXxLTwhzy0+3JL3vEqKtzvt0k0+7oeTPJAu
iTtR5rQ9QupIvVVY2z2pO6e9TfbRvJiNDj1dTRK9jpHdvFsqOb0+nD2+soqJPVMjqLxsm4O8DMs6vVGePr2gvhq9nyHjPYJYaT2O
TfI99zSXvas3Tz1KXAK9c98xPrWgLz4mB1M8N6kBvoNIAj0zQq29dVyevab9kz0nyLy9PFrLu9qj/L3i37k8ekHWPcae3TxeBn68
kmdhuvnuUb1KKwE+isPkPbk2gj1qAcM9bZ+IvbvvcL06xJG9O0UKvYEztDss6eC7JW56vOTwMbu8N/28AXXfu86HxLzMkpe8kqcv
vCrk6r1WhK29VyJ+PX8HVD08poG9wQYXvItyTD1d6Ig899oAPVA8Qb6GP+s9vqzhPfp2dT2aozK+oLpEPcB3tTx3jYA9MFelPdl8
gLt4C889xs2ovD1Jq72V/wy99SV0vRI9r72d3f298TX/vcMinTzmmBg9ZIQTPVpOkDzN5le9QEvAvTRHRD0IvaS9ZKG7PYsVzL2d
/so8dkyvPTg0mzsdLAO+IPY1PZjBZj3uDFM9FTCWOqSqvj0AqMA8CmnDPUselrs7de48QJeDvHal6T2+B9s9u8EEPeITeD2uPPi6
Xay8ukLgHL3Cdw29kKcpu4hFlj28Dw8++jtrvaALdL3zN7Q99vxbPYHMxL1c1008kJWUvFV1lDtPkea93Ax6PYbyWD3A7qc9+MCR
PTxTID4Knjk+VV/mPB4VO73+5Oo9ZH+0ve4WAT4GW+o9UBUqvuFKgb0Klqw98v5/PPIPGb63Tv+8NMdLPUWjI7zhu9k7tdOEvPSW
8DzuYog9UtE1vRgsFbzev+Q8M2yzvQNmhD1oEmw9SvaEvSR2Pr4WtcQ89NYROwseGb38luK9J8QCvlR87DuiDvW8mtKuvdKTyL04
yZi9hI0/vH+55r0LbCK9igjPvBO3Ojsviya93ML1vOzJFb0/6sE87PQ+PS4TdL0qCGQ9iTH1PeC9RD0SUj09CMw9vZVjNL4YIaq9
FHKkvJDTpjzFOM+8SYTNPGWz2b0B2za9/E3KvUI8l72PL3O+Q9nmPIVMez3X2le8dkKcvZjJyj1aYBg+IkE5vfUmPDyT8g88vvYB
PRUsDz06rBm6tGO8u1PsNz2Ul5q90G9pPZPPpD1Vuaa9uMWjvT8nJTzCwoI8gunUPX5n17xD1gs9tMjpveipWjwKtWI8l2urOlr+
qz2lvus9hH2/vZpssT3Fk6M9wFaPvfiZEj6Oi0E7B+VevWF2mrrY/Yc9/G9gvTpqhT3Iyl48amWivWBG1TxVd589sisWvr4ixD2O
cNq8+hrsvfn6H77dLIK9dmIqvFKhVL2C4/M8sFFXPbfFor1GYp69JpDRuwCkCj5HrZk9gXtXPZ39v70RN7q81MPtOz6Cw73XVxa+
kqIbvGgriDqMvEA+tZ6zPYH2FTyYSr67EzmTvfoVlru0rDG+AC/WPDrtvL17ZAq+/hubPSCJxbwryaO8/7eHOs1cMb6R4zm8l1Yr
PNOImz1Gw3Q9BZ8uPatIMz0EAAI+zBLQvE/Yab1r3Uc+o/bfPcc08jyYpsC9dEvVPWhAFbyygU08nGPJvaQ1Yj2Y/Pm9+9cfvWqF
Rz0qO787vCC7vQs+hLwlZLK8xAFIPPHsAL1+CTS9pjlxvfHhEb0HN9G81hZTvAxxpr3tyFW7M1vGPddqnr1qv+s9/kS+vfTP1rse
Hm+9TzOnvX80ZrwZ9t299DNTvZUIPL2X17C9A6vLvdB96T2bdiq8AABkvbnLKb6C7Eg9XdMgvgyPlr0IE6w9l6GEPU3+8rsy/Ra9
AQ8YvdopZL0qqmE95hVqvbt7vzymVwQ9gvOcPdSQqrzxoLW92vO1vbA6nT139IE9rnO+POXM3zwkfRc9iHcivhTa3j2oKk8+KFxV
vs5sor2t33A9bEA0vPKhKD6UJRa9pzuwPJIRpz0Yc4i9gZQ+vIRyQb7Ycwo7wTyWPDXGiTvlLoa99NSsvYIcvj3ZDR+9WyLOvFAi
qT0lCQW93uMmvboHET0ic4A95iRMPW/Anj3kMFI687kCvcxyAD6Iklq9UFaFveEiUzwRT8i9j7EaPb1MuTzkjgG+9zqzPESsNT2r
TZc7kgTgPXq+2D252JE9j4wnvoiyGL1Gxo49Z22HPBBFQjyRwfO9FWooPkKUM70VUK889EM2PaaW0jwQcMy9vloZPQlGST1QeoY9
oGJGvNKzn73qlSW8dGlSPGeE6TvDPz89aKNbOEhtUj1QGdQ8KAAYPqOl173q17a8ozR8PTFxirxO0RY8HtqBPb1y3T2frxK8D+rK
vJb7Ur3V8Ak9LvMZPUq6Ub0cExq9awmAPQPA8zw0AH48QprDvZxUmDwWU+E9uE4WPILXiD3xjMg8CPapPRXA5zqmRN88jHXevLxS
gr3+LcQ9LECDO5SPiT3zhUS9Y+LQvX5rLb0YetW9FMlZPVdRgDzG7Po9cURMPbbWSj0Gmz69LhnnvBn0H71So+G8Mv5GvcVOUz3G
cKu7JJ1BO8z0rL1Rw9E8w0eHvcBgE72Cunu9sP3ivW9Zlj00QO09RkqivYuiar0H9CO8u0EmvZA3x7zgCYK9/IPCvXGPIT3Iq729
Rlj8vNgDoD3EhHC9bJQDPX5PCzzOOJ+93uwaPTTp1bv/1Gk93t5FvbWsLL1EIIO9ElesPAYOFD27+IY9sSt6vRnMCD3tNoK82tKa
vfcDWzzxp0I+ILwXvoqFtz1Ua7q8euobvDz8CD6T84Y8abCcPCz4rL1boGs9GoEYPSMJ+z3VgGm9UsKdPCZp/b0DqDC9/jXgvGc5
rz1RmZc7vP3pO58jwbygt+q90msSPgD1TDiSjRG9BZAtPbjgrz2h+i88Wu31PLlqR72eC6i97sHPPI4AGDzrf0Y90SCNPWgckD28
+5c9/tLRPFtElLyCzgC83NIsPaYvEL4sdBe9U1F9vaSNCbyZ6rs8osN0PVvKkDzmAuI8Wu8YPrAtDT4fn6o9xjeRPXoxArxyamK9
/qLvPEpBubulNXy7qpnEvOuYFr2xuwc9WZy3PYDwDz5HrcO9rnG8vZaw7z1x7nS9tn/bPVJNvD3zB6C9HU3vvBI28z0fm2E85RjC
vQqnSj1aoQi+/vS4vUJc8j1S1cs9lphXPcTXAD3kQxg9KsLVO4HVirxSeEK8FIpwvVCXor0KCvE8Ed1sPVy+Xr3+Kvs83HWKPWzd
1b3o5a29hKJ7PMAOJz3mUka+T7qnPG31ST2nms09tOCTPfvrm701DSg9zs4DPc09hz3+VsO9YT3bPX3pPr6T26K8jauePPqMF73G
aau9UdiSPSTl8725AZa9LtmWvb0pir24Lw29unaevQEAlr3dJdk72Fv2PR+cAL0v6AU9BygsPSR3ZL1QEHC9W90fvTsQBjsyT6E8
nkhdvL72dbzylJ28IHFzPpijMb0YK3C+8kycu3qf0z2EajI9tFIzPlHs6D0M7CG+DG8yPfvbKb0rDNW7hoSoPBUBJjwtF8m9WuyF
vU9SHrsilt68KElfPUGLUb5a5Ns9HxefO75EjbzrhcK84siVO7AajLvz93Y93kvAu4uqg73ulqk8gKeGu8lWO71Wopw8ulWmOifB
rjwUPra85LL4vZpZfj16B5i51LXiO/y+5D2ug2+9v9JcvTvnKr2eLdw8rvuauzH1rDwrmD09djqJPY7ZYT0Bv7e9zrkOvbLO+Lzk
X3S9Db5lPbsjgLv9WpA9q5cOPTKs8rwCkqU8Q7Opu6A2Zz2ot4k76ujEvZgmFL1DgfI9KLlOvPFv7LzB0m+9HhYxPTw2FL6zjdg8
jUUBvSIIRzsouwi8RkpJPSOZAb7BePO80g7NvMDXbT2VZJI9GkHSvRpoIj2Qmpi81MEuPQm7gL0o5Y27JzMXPfVDnzyRouQ8J13X
O5m5Ob2zTrM9UbW3PZCeX73Qs6U8+EWUvde8jD14LZk9zBQPPNT0gjy/GWC9z2qPPd4FiDwhJAO8+vBUvaS1Nb3dW+y83ZC6PHOB
az3uTXo9uVxDPIOwKT2UNR69ufY4PHVRLT3CFW09DOuKvcJU1j3g7Ke8U89vPUAfNL2eEFk9BpmTvTx2Ub3aeki9XTIKvbZdAL0e
IYg9kdiavbUvAjzgt0q9LagWvAJqKz16sqq9GKB/vZr2Gj5SZp485zZJPcXrJjwPOp880BAUPWnQ07rHXy+92FzrPPnGfb17Uem9
JLFtvXUVjTwbwY27hSUGPUiWl70N8ii8gJPmvfaIG74SOZM9ryiPvR/vDD4oxiG+8DkWvqxCAT1biUk9axcoPgqgWr2hQA0+3KvF
POEUdz2pnv+9L/RAPblJ7T1+DBy+PMIzvecFZz0UTz49KHIWvUxrrT1ig18954mtveXMAD3UvzA8yiVNPDCFJzq6C229dCvVvfSh
Sr3+nVe9nLOBvZ20t734cb29S3pCvQxTG71/ph2+3iIWPY8NC73Eds490IcyvTlylbxZT6Q8MuwVvhfY5btqPB09hIOOuAWWgL3w
Ku28IxaBPNQiOr28Oku9RBVivXE4HT5ulUE9MXgjPRivm7sJHAe+5H7cPZe4rz2B3N49rk/CvBRdAb2awOK45TePvU9kGr7OxwA9
WjAYPsvfZL18Vc+8iBDqvYCp3zwLWj2+f3BtOlDb5rd+Jkm9DXwtvk5Dlj1ombu8qRatPAA4ZzzOq4I8IObUPRqDoL02VsS8aVkI
vsDKPDwrCZk9g0uXPYKEVL2jLky9q8SMPJmSdz0ScEG+wcwvvJexvj0dwFe9qjJwvWhH/Tz5YbU9GOSmPDwvwrxECJS9FS3OPcBa
jb32azq8RNrIvMhyHz7P98O7D9vNvVa9Ir28Fug9OC7hvejbqjwJU8q7gOGJu3rwOrzv9PG81BajvZ8jBb65MpG9fbbyPEJgg7zI
8N+8bAY2PBKFdD2hShC+mOlMPdTZtb1Ectm9kHcVPXIUGT6gfFC9OcLDu9AffLucNY097O8zvq37mjyv1Lm98MWGPa78Iz5U9qO8
/8BrvSRrhzwARMg1pMmDPX7hn7yMuQK97DjdvaxrabyG4co7xoaxvX3hlr04Z8g9ZHakvKc1Cb2afho8RqvGvfUAvb3ULAS9b7Ea
PShyBz5rT5K9ABcgvXHnhD3q5pO98K16PaLeJrzcIDG+/H7vvFWakzyCU9k8NwWoPCz4zDwyMR49mYLrvadSXzu4xAc99+TePN8E
pT0m0GM9WWcsvZf++jqYZaY7BU27Oy4jvD3QC4y9gWNju6M4Vz2T6E68aMIZvVLhA71i7Lq9iiZ1vQjKXz0wyh68rWLOuy+75L2n
urE91mZBvXw5oT2seOq7JnoJvXI8Qb0ztKq69CvcPKSXcD2VRx07l+48PYqldz3MFx2+bgXkO6p1JryA8ay7imWdPLe8RD3En/W8
23V8vDx41bzFSpI9QAdQvCsNfLtuM308rmHau7Y0tjzFfPA9f7LwPAX5E73C42O9wjyuvdbYrr3tfgG+DP5nPcj9ODrCVKW9LkhB
vNWyDT4MWmg9AKLDvQCf1rvzaFw9MltyvXIn9Dxybqo8ktxZusPWf7z5d0k9CUNXvUmb0zzHoFE9yi6hPGP0LD6R9mq9TynvPS5Q
GDwi12+99Pc3PtYxML4haxO+g+26Pd+FmD3E47q9PcjSPbS7WTw9Szy+sxstvm38Aj57sCe+pVrNvTyTkL0G1U++/MOmvShcdb2z
G8W9o+00vCBU5b3Dx5S8aNILvp7OtLsqZY88N3YIvoap5TreYF09Sl57vVVrg70SfCC9uf+NvtEPjr2Up3E8fcUbvW8Ua7zsJj+9
0fuJvSexQruktpu9mpaxPCGbnrxmPbe8XBPRvJzJyzvD02s9V09evsQFVj3ybyU9QgeFPFbAKz2XwTs9f8gTvFQ24T1Q04E9oTJa
PKKfAT1I6+29V5+zPZSOwD3Y7tQ9eNitvekNEr0aesa9bE9nPb4GNz1E5Fu9Dk1svaX0qLzFaiy9eFqyvZM51ju6Y1g93VPzu7/s
6TxtaZU9pAoLvjCrjTxKnSO9UaFLPTHwkb0Kj9Q8Sfw/vRTHX70Qeuw8n26OPLLmhz2Os5+9lHMhPK7EqT1VYBC9YGvePX7Os70T
zS+99Ge0PVWpIT0wyjE+M6KGvfrDM77t3N67IspUPdCsnb1Ygli+30DAvZSW+DypUdg8OArRvfKoPj3UOg2+RqvTvQ/K5ryioC2+
SlF7PI+ruj1trdg8w+cEPSpZ+Tx7tig9MoHmPYW/k710iTA8wA0wvRMQBL3r8wa+0iJ2PZOHLL7XmCE8L5rgvCgZbr0dRTK9/VMI
Pdrnz73WRyW8qkBgvceJFT04rYG8g/gNPsVwiDwKKyC9Xt/0O3Klr7y6Spc9tvC/POKLKT2Eb+U8X3b6veoP/TtkFMw9uu/nPanb
/b2Dc7I71ZitPbyr9z2mDJs9OsZPvJpVD73Q5g+8BUkAPfe+JL5cPoQ5FVrpvGOFzL0edWC9uEp8PWuWjL1umzk8/yYRPU2E3z3R
Go+8rElSvhp0JT4E10y+Z/CFvvd1u7yqCne92pUevPCrJr6ezke8pta2PU8ZKLxqzVe9wvruvJ1utb34SKk9QX1LPADQGb7kmGu9
23SOPYiTYbuqivS8FFGbvZgKRr3hMTg9kCv3vbiQwzsPaNa9M2SZPIPGj738cbQ6FXfovEZFyzt4+YW9J8eIPbBkIr6wni+9SJK1
POtHyTxuL6A91pBFPVpsurutRM49v5eCPDMlVbvHAIG8IxdEvUy7Qj07NQ09oiVjvYAbT703To27kCfbPcrl/zy0tVU9iU2EPTOH
czpOVIq9CQDQvRw2hr3pBKe9PvuIverrw708u5i89UWhPUlHwTx/1ec82FsKPlC2HD7j/nk7gLfAPJht7j1I9h29uPE1PYfRabyD
cew8av1cPLyNu73b6ie8Vt1hvaD3nL0ReBM7thTlvAzixrvuITC92nOWPSjijL1HY/67TBzOPCSltjzkZCo8+LkHPc6Y7bwlTYm9
cgQVvWLiyT2v4o89mhcNPSGcsrzOP8I9/P9sve8aB76Rnl49M6QYvqyUbr26cKe9qK3OO+N2UbrHajS87mgEPBd/nDwFtBC93w6K
u1i9ar39f0S9REspPNadqDv22oy9DPoWvDtpB7xSTuy9CltXPg4aOT394Y69iMuHvSDKRz4KHAO9zmrhvSzpjDwzZm68yRC4vRxe
zT2pZ6a9CLsnPmwVujycyAk9IthxPeFKXL2h9xY9QjKzPXRX/j1EO+I8GclnvXGUS70bCRY9chRIPVSOLL5lJ2484j5DPZWkWr1y
ywq9xuUGvFR58T0xSty8aQW0vRHxBj5Lj3m9onEaPfJJJTxHK6G5TjhSPajEzbzJ8/q7p/2yPRoeszxIAu09VWPqvKbelL0lXPU9
kZVAvU0p/LvZ8869WVfuu2xNND1K4M6894/lvI5T6j0O/4S96PulvaRhALwCUAy+AX3bvIveQb1c0tS9f4MdPcT8A70kFL69iVud
PbaAwz0JiD29Hc3mPGuo3DyrUnU9cPDiPFZyhD3Ol6O91GiwvclyPb1e9rc93DlhPYCdNz28pnS8Wv+OPZs3H70SAPy9M5n+PetT
nL0deJ+9rw8RvUIgwbvYR5g9FFdxPZxoyzybZ5y8nIK2PQj8Tb5rheQ9CCpHvlvC1z2vPlG+RagqvXW07j3ia229AE9ePNHaLj2f
0ie9P76fPc4dez1U0Su9FE+hO8zSf7y8wzi8ntmAu2xmW72u3fc8ED8FvIYrHz3amMQ9il+fO3nHhz1CcAc+OVVAvAXZdr1vm2S8
UxFkvYwM1L0muQa9naHAvP3hgz1RPmM99vMKPYZLhL001yO9R/L9u6S4KD0QQ449FMyevcriTj0Dyza+uj+bPfoJPz0EhXO86H2N
vKZIDL0ZMWM8j6UEvl1rtbyE/JI9gW+6vXQwYT0M5gU9BtVYvXqGTj1bZkq9YSqVPApYd70MN5S9pK2lvToEcD1o72u9zzIAPQcJ
ljxA3Ui9SPKJuY+yszxgtTI8UbYLPfTe1b1gExy+9M2fvc83nb7qvfi9/P7ZPW8TdT4yufO9HCdpPaPIJr2Hjj88g+ECPdgGsD3e
sJq9Vc5IPMJDwr2uWBU93E1/PYGABD3P8TW98jaZO8ju/bz+BKM8MJSBvT4fsLxHLGs8GaHPPe6+AL1z+YG9gjiIuiamDb36wuW8
u/2jvV3AFT11H0I9iY60vaqY072BqWy9JlFBPnJH3z1t38w9NsBqPYniNDxLUwQ+KH9uPW+OQzwJFRO+PuRXPjQDs73IMa26xGO/
vW0yQr7Otji+ajiKvZDlTb3ovTs93PYPvYpAZ71a8z2+0Ye2PXKNdb2lWcO9RkluvdeyNz5TBHE+VIgqPsAD1z26crm9qF2CPZxR
3j3DHR6+97O6vHHZPLxeTXA9ddSmPdWXGL0TF8Y9pnycvab0mzw/mTi+vuScPYNe0j2cuCe+SQ/LPY6NmzxVTvQ8V39lvfh2erqs
p8+94qw8PE4fizyIcYy7u4GjvBrXXzwQsAa+iot9PYk+hz0VssY9/sGBvVn9YD0SOdy8wOEevZI1W7v6kQW97f4bveZfTbycwGa9
wqTLvEpAxLog9mO9WxqKO/6ncbw7uRc9FlW0PMEViLzXrW+9QZ7JusRz1r18NE++W4wxvk9E3byyJom9ginPPDtL2j1ASFs9Jnj5
vfBUVL3R3sK8LHp3PZcT0Dyghu88/SudvXCX+rw4RII9J9kuvRStNj0PZCQ9yqeHPYKx1b0MXZw9So6hvM17yb0uYuA9Ut5FO6x2
BL0qy4m91nRuPTY+VD3wPHK8U4eHPX27gbwboBS+McS7PGm7Rr5LZMM8sdPnvRTYRb3Xxxk+b8oKPq/lsD3zzMC8HmCcvUamYDyl
Yzy9h9TpvBo4OL1fJOS9QpB9vfgskz2bwIE9XMO6PfMcZzwuEmm9MW94PI1SF77npem9O7WEvU2kBbvWDkq+ZI7ZPcAFn73wCa+9
NI2KvTSSt70qUaa8Gu4TPSkCBz3Bhgi+iv6DPc7QHb07D+k9xo5rvJVZiLwrECw+b4dGvLsMor0M+9g8mSinPayRUj1Yv3u96rbf
PBUAFb5OMAY+p/98PCpLqz0sy8w8u2H2vQ/JSbtFOX29pWCWPavK0D1kCL+8ECEevhvQSj3iTTG9hS/wvUKY4719Kno9unj/PZl5
qjxZ7MC7YdahPJemlLyehCS+WlaVva+Iub0FnlO90aQLvgnXar0farQ9L8DlPNAsQb3IkiO8oJ1SPQ4vN7tT3Rk8W2aRvQzlMb1I
TlG9NSMVvrf/kDtUKjC97ikaPi//P73odTS+S50OPXSmbj1EZMO8xqsMvlaQD7yCwU29bgk1vjRHhz1/Jag9QEIuukNONb7WYpw9
qYjGPfj5jjrwtOo9SKGfvdYL4jtwhau9BxSBPVgHRDwXLBO+HR5HPcl/jr1JSZc6kvhkPdFOsD0M8bO9xifeuyx8i71S+z49YVcq
vRygtzyXLQY9ZeyTPUQTaTykDP48bMl1vE/SJj2VS0i8f0d7PY0UmL3M+Xc7m/suvXtTwD2XCBc9ZYPAPNhfjz17Hzc+4qjCvOqh
570aC1i+Mi6YvVYs0Dt40zg9MDA+PHvwGL6E+8g9E9tbvSHJq70E2t+87aRPvdaBh7xfYoS9eSfXPLxOBL4P8A69hvvMu7RB2j0e
C069HNwzvUUmnr3wHaS91q8SvnhErb13ZkC9ETbNuxVc3buX50a9NBSDOj4mmT162C08EJk2vFXNQL06N3Q7o7UIPZf6Iz02opo9
7RAjPXlFxLz6//g8jruWu2kXfbt6xUY8YCYRvZbpvz2sXUC9//76PTLBuj2eL4k8MkibPXg/p7wa5v08zCr8vGGQirzmOya9FJaG
uSevGz7TLSQ9dpHZvBJJMD0ILX88PRfOu0lCsj2UdXW98JqMPOpufb08v1q9eaw/PVXQgbyVvyg9A9+kPfIkKTxD48E8B4WuvYYs
L712MRK7VAf5vdKGlTm2EsC9LL2YOwTUX7xeDoM9m3b2PEKa2T3cmDc994mbPX3jJD1s3Vq917rQPHYHqD1GMIQ833W3vTGNXDys
JWI6iOfzu8OAKLx8fKk8K5pmPHgpJj75OoW9QMLSO6ttTr3iNow9XwgPPXcPQT29YTS9C/BMPVPeBT2vej49INzrvUbuAb4/K0e9
oRCBvJjW+j0kj829+9UNvOG4UL2fdwu+ZTojPR+FvL1xTva9RRVuvdd+db1V8TG9DGmNPRgsMT6TG5y9rACSPafkJj4b+Ao+0wD4
PSrVjjxYQMw9BhLBPD9xPT3loxM+cGpSvero2r19X72767uDvWyKMr7m9TI9JFS5vIAN9rz37qW9vASYPHYdGT3idI47Cif2vWTj
MTrCoc48lA+cPaYoEL6wXZK9iKebPcQnwjvCoBO+mkQcveNjsT3fxTM9QKyEPW1mLD0UuCW+ZVVJvdChyb2Mp248Upy2vVOglrws
GDI9+UezPL0ONL2RI6A9Gd81viRDIr5w+ui6zj8+vsmOBb5mPxi+uD0qvVz+m71KFp29fCKkvVLFAT7fwrS9HC3jvOI6izzYYK89
vd3cuzKNwz04j347uGi4vMhxp71XIbW832ylPe5sBr2/8468yXtpvDIzDz1DDYG6U102PU+HHb18tMG9DbwSPuVulb1UIjA9Oc2S
PGhWer2Yuzm71rPJPaYC3bwgEEc9CAEGPLw1PD5l6hu9vm6QvWo6rr0Pt9w94fbYvfzWNL20We88lrvgvaZynT11GNS9sKu2PByz
6T3+tK09Bt+DvaIerbwmMOM8yGjTvYEwmbtElUU9aRtAvVeKPz1Mg/k7Ahc/vR+7Ij3AY9K8/JOcvQ1+DD1iiVi9GXuuPYCp2z2y
1hy9DYXVPEYfgr1IyKk8cgmMvfF+wr0EX/k8PPCZvUMhQDxFb4u8afdTvR3xFj3WQb08lXBoveC63734elg9lf2LPDsNxzsflxm8
0hNyPZpqFbsbJEw9ov4qvWxHdz04hJK6agsIvdi0Ur0LSkY7RckTvfI7HT576kO+TuPfPahI9zxc7M89LPYSvYq/wr0qux26tAR4
vb42kTwqC2w9sC/ZPSsHaj3x8ao84oAtPavnPj1j7FO8m1eFPcLx0bwx54M83mDoumi9hT06GmI9kwcOvV4V/rujjBc92NPAvTJZ
G74X5pI83DcSPiyi0jxyFYs9lJsWvZ6REr76Nyy9IIa6vQzGgjxmXCO9eZMkPUrVcLxAVXc90YybvN+li7yTHMY9qDBIPUVzKL2I
GV48f0tWvYRfPr76noA95W0kvc44Fj4swWQ9JA53O+A2Oz3PKx+9T58tvGajlDrUNW08U5CnvFUBob3LRYM8HeAjPbcDVr1WJTK9
L95QOx03SbxDeA6+ImMkvnAGs7zZxOu7nAkYvboFFj0iaTQ9ucTRvJaJW739LZY91R/XvdOIHL3fkLI73+2qvX6mR73Aaea9Iecj
PZZ0dL0PXJ+9csWXva5xur2uTJ47Ib8CvRvoBrwtnnI80h6UPZLhDLxPHD49xdH0PGhnKjwchFO9dLSgvUG+yjpqIDy7Snz6vCLz
JT2izTu93TqYPSZW2DxsqFc9MiADvlqdh70Jf/a9L1JRvjilwD1Wcq+9kVqpPP5n1b2u/xi8Qe82PVnLEjyG8lG8418dPU8cWT0A
I+U8keXsPDopsD20fuc8h+YAPu5KaD2O2kC9rb0cPUftxT0FeRW9ZSeovY/fh7xJe5o98U4IvqTXUL7twQK+XakCPhX8Hr2ov5c9
Ig62vY3vDr5ybLS97BG6PMP1NL0cas46IZTSvcDM7byAhyk8jkpUPKh/Bj6GSAK7Vx6SPNDvPr4VGow9u3blvI7QW70sl9a9mefR
PctD4ryYX/e8GsjSvR4AgL0tTL28NBU6vdZYBL1f08Q85X0Wvnv+IT2CGSa+Q8PfvBEPlT2ZBqg9GpydPKKftDzs1Q6+zoTQPIHf
ibxZYiw9VFqDO7TDVj3NX/O84KIQvdG4/jyWYoA8jrmsPCxnZT3BmJq8q32rvA2JNb3mfvy8KbnavQ3z17xIlfG9R9a1vReFrDyr
qCc9jB9BvMLAHL5jjMk8mnXHvVwq+DwD4F09wfE6vKm/5jx4RFA9MVOGvSijpL0TiUC9BlYevRyRuj342Pm9gDz6PUBww7wUeK49
lFBdPoyTmD1wS5g9ggvqPdSJ7ryat+o9aIetvAIaeL328Ry+SngNvXu01j1MkPg9ikH+vUFBWD2s6PG9PcXSvXK6Ib6vyvS89kyq
vCbHAr0qbZo98EFKvbIm1D1ptTW95KY3PBEb1Lu+wxm9shWWu2pEjLxyItQ9LUyzvCSbD70wd9S82TWeOxKl/jzO7lg9uN0dPliR
hz2vqzG9qKfwu06N3DwuGZs8y8CJvQS9przayTK+4MLOPWHYQb2WnNk7cAAmvdZjP73oOyw83ICPvGMHnT3/pZa95R3cPZwHW70r
iAc8HHFSO/AyCb3oOL87A4REvAmZC73Mcjm8fhy0vTJFTb0LlFw7UPaEvUnaOD1rC+o81mm5vdq0WDskzNo92UJjPdQrqDvqx6I7
FcqhvRjbUj3lPhi+0DS3vbPQGj2ss7Y9xMA8PVyIm77tNzS+jQ9mvQYa1b35yHg+Sl/CvRkuYjy524I+DpUoPszDej0PDNe9PEqX
O/K6yT0sAQE6zPAqO72yUb3sTZW87rM0vdBWqL3c8zi9j7rJPa8wgj1EWLS9MFhGPro0hT3ctoI7tqmGvbEiOD2UZ7U8MouDu5R4
Kb1zMH69fgVivMIEBT07ssQ9Iq+TPfjd2r2bfHw8hW0rPeg1kLzuzJA9wffoPWV7ND6gOKw9+gi8vQ4Pqj2NZs87DLtsvnrJ0jwk
ujG9f0WrvWG+sjwQtXQ8vpzNu4+zzb33V269xK9VvV0pLj1u/I89xka2vFQEnb37sfU9FYtUPYD3DL5IOyo8JGqKPcAfJb6djOw8
9LIbPnlrhD3M3Fg9znzZvTlw27wWCL69AIaluaqOvL37lk++VhWrvX7sWjsoiVY9Ry+OOxO9rTzNm5A912sOPctDH7z/6lc7XirJ
vV05OD0XSpa9TsJ5POM1t7sVIdA93yq+vVH1mz13PgG8tE2OvBLOpL1DFVO9VE/uPbgXzLxyDqi8912TvYB3A70txya+2D8xPms3
Jb2p7LE9GkCWPPDjC7zqOsy8nO91vUeEz7xJK7Q8cv3bPLeV8zzliTK93D2svDj63T1aGcu83CyBPRce3T3Enas9w7RjvmxOgT3i
Kws+GLLrvRJ2Bz3ZhHc9V4WkvRBDYj3kBSY9pSk1vibRtT34mvG8wrssPaqdQL07XAI9A1SEOgI1JT7xgFg9qC+vu2jXhby/yKW9
LWnJPJ6ACr6igg48IK+JPZrAMLxYOq28W+sjPbShqztMtro9IB0FvvAPwDsJR0e9NO0nvtocS756yRu+D+fsvR2gnD0uAqu9iLX7
vXUgCTy90K+9HYLUvQV5nLzcQ/k8iB3GvWRZyb1+P7i9dFVJu+kc5D2TY6G9KJQZPpZQUL1LYcQ9ST0RvbxkH7001co9/nGqvY4T
VD2WmPW90DGIPbcvkLsOr7E9G9osPo6zwb0qVeU9H+1WvZakxr36gCA9k40zvkZQDT6SgvO9dm1ivjQunjossdo9gjwDPdCd+DwK
nTs9hNi1vHrRr7vg2uU92XwvPTFWir0+Rxm+oGlOOLgSR73vqWG+0sG/vNOlIT0Uijo84LjXvTp5Wz1sKnW9xFtlPYq3gz7Wl4e9
hDkovjjcIb6PHPu9O98hPq13eT26+bI9SNBpvlUsbbzRZ+y9YzeCvZqONb3xx7K9toR8vFG5NT0UAj47gfn0PSEh1r3wSK28TB19
vRhwvD1U/5M8njyBPJJsxD2Zkw8+SiH7vcpN6b1zbOc9JmTAvKn1Ub0ZHbO9sLIIvqQIsLx3Bh28PbN5PV7F471NXwY+jqrWPNxz
tz3i9149jvrxPQs5Bb6jGUW8xfGOPYdcPL0uNhG+Y+WtvNxvxDz9Kfq7BO+OvWCOBr6lY/k9vTXavY8b2L0mlza+frq3PcayoLva
szA8eb+bPWZZCD3otjK8etN7PYw0mb3v2AG9vKs4Pni+Oz2m4Wy9S/oVPCWQjL2Ijts9zjjdPc0/cr7m6JW9eT/EPGFeuz2zfRi+
J+dAPaPs4D0AsPi9tbkkvf/ZPj2uSWK9vApXPYnLnL1jkLE9bDQzvSS0sz2oRJy+Z3QHvQjDZjs+O3I8a3EguyMcuTxYeL29yCqP
POhm1Dwy9MS9FwBwPdopzzsAYLa8gAfhvYaNAz5Jd408Kd6HPctiD76w4Kq89HJFPd9Xqr0sk0Y9KYTZO4QJHDoLw3+9mo9pvfLZ
trwgiFu9R7HtPScrRz3Y04Y8jLUbvhQG3j0zudk8CJJcPL8wB75h2om9Y3IdvSFRMDwg/Ge8nMIbPZZi6T0k83I9MJfYvdxLrL1b
CQy+F0OHvIgIkD3wbvs8QgElPH6Up72LV8Q9Rh61PXy2J74oSxK+Gq8UPZLcSj5L+w08fOAovgA50b2YPPK9xo41PQHXEz0lUli8
ZJYCPV37c704l8G9+HCYPWpiyjuWk3K8pE2wPVIgYr00Jqg8CBYDPjSYXb2RliC9PyYKvgCLcb2cI6O8TDOGPThdYz2ZmEa8pK9s
O0ejAr6/x1E9NkJAPrjvMz3Kp+883t0MvkSgrz1GXUe75BW8O06ILj31LYI9nzW0NuJQUzz/wFg9xSWIPcUWLz0CFCq8CkAMPJY8
Dr2n68q9mt9YvWDmuD3oRYM9RodEPV58JDwtvRU9wt/9OWah3LyAQDI92QJwvWib7D2HnC29sCxkvSItBb6Uus09U/WPPb4+2zxa
Juk8KliNPUBqRjwTcJC9Gdq/PZsfUjvi7AA+zxWVu0K1hr2B+VI8+zr9PQVqnD36moe9iB3ePRnHiT3WJ6m9jfe+vMSunLxESP09
8BUUPFsA2LwqIC49Y/nBvBgflb6wcwW+8Fi/vUemcjyE09G6GFEPvljhJr1tue698KKePSb1pr3MK1+7criNPeFOmb3o1Ci9E5N9
PbGJIb0FfoA9LnQ0PChopr2reuc9eH+cPfXXWb3eoxs9dsDIPeqPMz7sMTA9YgyWPLJpTr3KJYm880QnvSKsJr57a6W9kuC1vR4b
n731SIG9H5DmPXM8GLy3PEA9jHtzPfIqDr2lBAq9DT1XPeYSaDwuNju9l9XVPSw5JD3o5iG+nPg6vgYZqT2TiiS95g50PXl57jzV
Ytc9lTK9vQOlMDrYoyQ+f/javSh3cDurvg++IO0MPdA6Hb4ejnm+CkIWPh7yn73qN9A8fuMuPNLMRTwzmuA9CfoEvJw7pz2ZzKw8
UkfWPTzyhL5O2ii7mKZyvYrTm72t+MW8Fs71PRipez0hydS8XdmGvHrV9jxp6RI9EYPMPQDaGL6x/Lu9+foDPjmnlL32I7y9pW18
PaPhSj3Y8bU7GdLMvW9iU70uhIS8SiEqPVvDWL0SgcM935quvJ4NvD2FxCW9feAsvRcq2LuVUtW9XLTpvSggej3Y/Bi+lfqtvRsp
mT0KIr69TsHePcDeTj2Fcac61svPvdom4r0ghbi9DBmMPE/6KT2cLUY9IbcIvOIczDwlTVm8FCvZve5gnD0AO7W9RPYKPlmmUr2e
NH29xBwvvTUeKj0DgxU+EpbIPSCGIj2BnbM92tWwvV6gJT6EAkA+BpECvgK0DD5yAvs8PvI7PSRj0L1Vifw7wBBnPSlhhj1fxTO9
+UCRPdRc/r07qzu945dNveyiGb5okaa8mz3cPZrEmj2Q1IE9FGjQPRqVDj2K0Hu96P/MvbgqmzukTZi9NedKvNLyjD0XrIo8KRXx
PSqkjL1oiK27zlgSPgH7Dj4bh9K7ainBveSNqb3pR+G9ry+vvaj0gr0+3pi9fveEvEAU370fc4Q9q4QCvjYlUr2C4fo8pmvBPW3L
urw0qDU7HN17vUfCGj1J4rE9MpLQvDmAz71hrOc7hSpTPlylkzzcxCu6huX8vKHxlTzqd0s6Ft+9PXYrAj3nj9i9wO3rOmivKL2J
Vh49aM33uRiQzr2V56K9EkoMPtXMJTxSSkA9/oP8u9SbnLzCVr29GH7fuihjOz32px+9aZMCPQlCU7w5H6I8j1WAPQ4OxTwP2O09
VQw+vYoqPbzovZo96mNUvbyM+jy4iie+3AIQvriiUr37ela9IA4IvnaRVr0w3ys9b418PSpyaT2CGjM9zNe0u+qp5by66sG7wDww
va7Pubyw5fo8OgjUvBPoWDwcGt083EavPNr/A7y+6Q29iNpYve4Dij6Gj8G9RFODvQWC2Dv5W6G99KTcPWEtarvLVRm9KPOdvYkP
E76tWma++lMZPkVcLLzKSr68HtpAPWQvEj3JZ5c9ZSH7PO53QDy68PI8n/mJvGM6LzwpcXg73JfavWBT47wUQw89pq3qvDCxLD38
+vQ9vV+APZsG4TxdJng9ngUJvavVLz5ZHBo9j0uDPRNID72HnVU93AhtvXm8VzwsAlU91JMlPb/sjb2+sy+9liY3vTcS4zs+0QY8
QTfRPcrxszseH2E9lY6GvRrMjT0A9ZW9sL1pvSycor2tpde7rXOdPJW4zT1n0zG91mWmvGCQvTy1v4S9Cqe0vLz0Gr0I+4k76XmG
PWa0OD2mCiG9eOPRPROsO7x6/ae5lqAXvXJrBj7RCfQ8tnyjvTNjvT0u01S9rBnMO1AQLb6KgaA9oI4DvbS1aD2iwgs8Z7nKvJnd
4r1PnXM9TxHXPceBRb0QmJY9R7C5PEzCc72SUYm8v3quvKXYv73m/re6iN82vj4rnz0QwpK9+BwePhwwnL0JqO69KqucvTuKBr2G
iu+9u1ZGPbqojj1IemW9qIamPL68wD0/Dbi9loC4O4SVlD0O7RE9EhFKvaV8pD2APLo83MSlPdnmwTwY5cC9FyMuvKbL+jwsv3i7
K3WHvboT5DvVIN09mp15vb6RFr6WsQ6+vkYtvY+AOTy3Pjy8b6ldPNhvw7xkQIW9R0uEPFz97b3g6Ug91wBovSvbLj44voo9LC3E
ve03q7zInuM8DyeJvTcJwr24niw9K8AFve5O0T3s88Y8PqiJPA0KNr3kkK68CRTMPdwyujwBJxe7kNJ+vP0N4jzAjQO+gRJRvbYu
jL7O/LC+PGUsvbq6Dr3oVjo9b7z9umBS6j2ckVA9us9SvImjFD4UJim8m5Jdvo3VrDyOas69YARBuJYGWb6Egze+QmuIPej3Zb28
RjM92Pe3vRT0yD2J50i+XbitO6sr6j2ysUe8HToivUO8Cz5CyEM9XOTPPHXyjD3vVhS+HXbJvF01fT238Bs9Xr4ivtxCcTwyaTC8
dwTbvQyehz2xo0e9Zb7tPUCPaz05H6M9SwfoveSWVT1PoZK97nAIvERvNL3c+ws+YnbrPSV4673vc8i9OiqFPfKgAz6XIta98GZ8
vXpzpr1iSyk8zJ4UPS1xNL3WIxk9sxtOvVG+Y70UeGM8I3imvaRCHD1kSaG9vLxKveQuXT1MTle+ujtvOQJ8br3I/cW981eFPACJ
6rYTxDi+3rDyvcQkbz0KDyi+1wiDPUVbuD1+G2u95h7tOyx/9rzg0AO9hfbnu9lHD777EZY9PuUqPZKRCLxs02y9/Na6vAcTC71O
w4A9F/0mvSJnET2Scay8frUjPVpIeb1mbna8tVqsPHiLh716QGW9VsSuPZXpqb2gxv076oZNvsjQpr1IyqM8IVjHvJ8aabyhioG9
IH/zvOVSKD10CRK9I2thPH3vJL2FkCI9fLDRvOsTRD1kJEk9LR08vVKvLz3UtS89gyBsvS5IKL7uleq9XESJPfLHKj1AZS0+vxJy
PeadDD42liQ+Opthvb+OYr3wAkg9oCKCPBfatDyie2g9MGQpvaY0Hb4QGso896aCPcwpsL3U8f67LO37vQv/rb2/B728inLaPPbZ
Srw+YES9+83yvdrZfj31Ax2+nvC0vWUCl7xetie+PZ3FOrBhbTzG78W9eCrMPcqarjzo3wI9f70Zvkept72znaI90uxwPegBUb0W
2Ag+IiaTPW2nxzxGhQa9hPVrPfwxpr0JdYE9LiXRvbql0D3X2yO9fHK+PTijKD3vr189bNE7vnYmDD1DEyM9M1aoPRsanb3Sv4u9
4E6KvZ5pFD5pxrC91g7VvWcEeTzYuyY9m01nOpqdvb3LQZg9OrOzPYx+lrzmQm88JnljPb+Rjzwhsue9ncY/PjZerrw/sCG+AbuX
vQjTljwG1ra8NKbSvLqLezzPCpm84/UJvInyHL69nX+7zj6pPWypeD3xQ5c67DoJvW/jPL1MrZA9hjlWvrw2072J7xu+jvbkvEAb
ET4CJac9SEiRvKhz6bsUnMY8UmyTOnAnTT4rzrS8RijTPd0iRTwlmY4+M3L1PH2Sj70iV4U9ZYF4PIrjbb3+ID4+YhhrvLUMjL3m
BA48KDytu6YxAb7vzak8ww6KvbO1/7w8EcS9dIHKvdtrx7zM06678NyJveDVBL6dfyA9e98nPq5vET3CdrK89tTuvEAGyDwmJA0+
alITvVYCNT2IQh29HGqPPbsDab7KjMw9SjzbvUCntz0QhiO8PuEqvqpuzjxI4ry9EBgnvR8WKj1MsM48NF2fvfncTr3Jn4W9xnqt
vdyOgb1eykc83ulDPXT/hryw8xC9UDHYPbM7Qj4o2Nw9RkWvvRMb5D3MlAO9MGZXPaZFLD43r4Q9an+vPdb9JDwx9qC9hDW6Pb7x
pL0NbZi9XqBRPbcOrz1+tLk96N/RvbcVk71y1Bm9rO4LvAg2dbzkCbK9360tvLkWNDuENse8GNmpvNuYoDzdoXY9nDIzvYojwz3x
Lem8Yf2rPZ7Xkz3imI69XE0pPN4oib2i5zC9G9mnu/Ivh7sHlcY8+zQPPmTLCL0v6qG7c28IvYicY7zD+eY9PsrKPYIjA71y+nA9
tRwcPSh5670Vwuq6/1XyOb6aDr0zZX483KhdvcSNArx6Ci88rH2pvWpY7jrezuE81jxmPQikQzzPe506l/OqPORuEr1yLso9sg3C
vfbK/jyV0tS9ctJIvZoKdLtuVMI9Xt2AvDTCfr1wfNe80tw+vinp0rw6lAa9vIqGvcV1UT1oSyS9f9lpPqyeRj31Vpm+SsIcPebU
wryS8yW9O8PLvKvXjLzc1u29WlWJPXAvT70g+vW8Nt3SPEa7M70yajM9nxSlPfesijusPgM9tn7ZPNifzb27uLS78HMpPX/cGb7J
ehe9c+vqvSqft720EOY9jZm7Pfw1O739TAk9dZjgvTaqbb1Aj5W3oqsUvDtnojxM9pO7Uo5jPTW/PzkD5ye9qz9KPUh3GDxhAr27
ImiIvlJjkj6wJTu9vuUYuqu/ED4p5Rk9nc4UvX7VgD3kDCi9gJ2tu10Ixz2wRYU9mMnZOzDRxr1lP448uHICvWF43D0SmsI85iYU
vTjTcLxavLe7r3zPPEbQz72UwqM7w/ICvYQklr18ooE8sjXDvdBB3T1Ers89HfXkvB5A5L2Va6G7o5rYPNDarr3dSnY9TkeYvAIX
QL0Snhc+nuGQPasTyL2R9869kE2oOy6jhbz2VrS97+zQvFepCr5/zFY9QC+0Pciim715Fx290bhUvd9rAL0EfAu+yUsUPZLs9b1G
IOA9EyrcvaK0ir2SVOy9P4uLvYLKtbwo7hI+EpREPdYJCL1DBwq6W0OXPVL9vDu5m2Q9HBM3PcV6Er7ECZU8ckOSPaxC0r3r/z+9
IbSvPHxhlDtm/2480g/MvFbqoD1Qkgm9tL4LvnKR+jx9YAK+1/gGvmkxnj3ySSM8+uBXPdSMcrxCPI09xnCGPWQkkbvyVC09XGYs
Pm5IZjzr5EK+DK1fO5ylOL6Ryxk9fYaWvlfI1D0LuoI+uWh5PXwJwz2SRGq9z0C6O+RBUj0QSQc+XbkOPIaLAz1oKOK9GIZGPfyJ
pr0TOCa91eXNu748dzucu889clT2u/qrkD0fWCw91IYiPZqWR735HPG8KSOXu8CFBD14AzO+ahxpPVbaWrzNsQQ9JV+cvZiv7LwA
Dqc9LzswvTbvjTwU2QI+Mk0Fvi/C4r0zWpK8HOy6PSbz0r3wyDW88GecPfA6yb3Aj0q7jQByPZKnHjzo59Q9Ui5vPdHAwzxDJRy9
TkYDPWECXL3pW469mK5PvshjLTucXiO9VLmYvHx8mD1t2X48nFBNPGA+Nr3YcOu85zDAPAvYqL1beTa9OJ5qvXksPT3i+3m9gntP
uhl6Ej3aIRE+TxVqvgqwGT7pszG+FGdQPQJbSj3ULnG9uNaqPTZewL3MbkQ+9KMsvthUSz2YiY+98ODoPCalrLwvsOY8RTu4PVlk
6jzIORO9WOAAvjpyFD4pzCu+5O+8PER+JD3oUdc9hp4gvYNT9LsPVyS9UvPsvZBx3b10dt+9N8Bouz4jQ72SqRO9yz48PYzaBD2y
NXs7O/mIvKB1jb2//+c9mHQsPJmLsLmlxak9ICKNPVBZkj1Qepw9miaaPW2igj2aoJ88kyngOwn2nT1DApq9qDspPWxyLbz9/0u7
42ucPWB8ED5HSsQ9UckPPtLlrj0/NsU9yc2HPElaNj2haiw9FksyvRZYyD32hSK9ZYbZPCoDkLzccyW9leDau87rgD1Yacu9l4hC
vWcNjz2Uyx4+bYMcPCPkSjyi5kS9qo4yvmHPgL5KdE+9H6O1PblqCb2YzDG9+ksPvR90gj18UmM9zvhuuwPSpb2/iqs964mwu7m+
Lr0KV5Q8dCirvUkLpj3ryZw703/TvHS3ZjxewP895PmAvXE7RLyX7bO84rsevVWilT3Iyc098YYKvU5xTr0LWZ88JFfJPEM+yj3J
aFC9JlqkPFbRjbwB9ka953oevTIZjLzsIia9/LP7PNAjejxlt4E9G2OsPRdaM71tuQo9dOctPXE/xr1M9oI7YvKIvmbgRb5psza9
MitwPGoCwTyMXba9F8oPPdhghbw4nC0+adoJPqc+xT0dpo89WB6SPFljzT1wyTm9t8BqvCKfAj6pRPq7LFYKvue17jzqEzy+CSL+
PfFvAzoOLdY9AeIQvTcqOr0jA+Y9xHSLPgX37TyDja+84kIkPnxcVL2ANk883zsJPfoopbv1KPm9PoTivclyk70Tyc69atVmvbvP
AT6lS8q9i/IivQgDmj1Wm0a8rpUiPliKsL1gMro8drcXPSh6JL0Blma9IIgtulrlibyt6gm9ifDiOwNTUr6JWzK+9c9QPfrmtbwG
Gn+9MsJevdBowjy6MMe9vCaWvY6OGr367a+9QFuUvGn4L75vizu+1Vx7PfMfRT2D9Qe9G8LcvWzQRz7/npU9CvRcPYzc+D0c25k9
OYrXvCa89r2kH369foDNvWFvXb5Vc8092MldvHAl/j2MII+9/u/gPG7TSj0qZLa9mCtZvXlp1rwZss49KCnwvTICTD61B8q9LSAR
vBlIkL3GTBK9ZCPbPeCYP76NFRW9L2LVvZIqAL392Se9rNRvPEBjAL0DSw49iCnQvYz64LqmcS6+iv4ZveOHXD27Ey0+5KfAPOpg
wL245mO+587JvcK91r1fewi+k1/ivPWxCL1RRjy9RYfhPEaCA77yHKi9cpJZvK2HHD5FYVC9D4AFPtQk47weN408BPYevdEpar7j
/QU9wCvYPRXj2bpS09k7pFPOPUXeNb2t20m96CaWvfGhET7MAPC9
"""),
    'res0.1.b': ((32,), """
CbaBPNELAL2S7A49G3+JPNbOQD16Wb08m1f4vBGPjrzJx9A8NXkMPAWjBL04Vhy8f6lVvfF8iL1vAG69xvHNvH0SvLwcHpI8F21f
vcBzW71kXhS8gOgwPe1P6ruqwh29itw8Pd3snLx1nIW9OzElvQWrQ7t7vZo8FadKvaiNTr0=
"""),
    'res1.0.w': ((32, 32, 3, 3), """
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
"""),
    'res1.0.b': ((32,), """
0aGEPO4Qdrxbe/A5F54iPbZfNLzYmjK9eLGgu2QzgL0uvuO8Ej6gvPldCrxEEza9kbylvawUhDwKjCs9bRhJvK6aSzzi0hA9IDe3
PEKhRb05r1C9htfevFiAmL26tgu9LrDHPOESrTyuy6m9xDBoPHUBozuOGim9nvULPXAzsr0=
"""),
    'res1.1.w': ((32, 32, 3, 3), """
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
"""),
    'res1.1.b': ((32,), """
rhEQvQzcKT2761Y8Cp0PvWCg2Dxwrs48fOFYPI7/RL2diKO8bPbcvA25RjzAZ4g83EdWPQJmTjyM5g08UDU7vQ44y7zZrIe88uV+
vTe/0byqEpe8p9n3u3ryWj3yHg+9olXBvPBcYr33LVU8PD3ovC5nyryEgu68di9qvemfxTw=
"""),
    'res2.0.w': ((32, 32, 3, 3), """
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
VMDLPMT4mr3t/XI8nFwevQrdLjzy5Ee5KfnLPMjvZb2nSKK5d6g8OrSkJT0EVgO9Mff4O7igCj2c0a48V8iFPDppp7xdNZe9POcL
vY/RjDvxyxm9UuTXvHpxezzDRDU89PuqPNoMHL2T3Xm9whCLvIDnrb133Fs70/+DvRzfIL11GAa9Ng+ivK4fib2HUQc8WbMTPbOo
rrs21As8uaLjvColeL23mkO91s6KuxuOc72+GeS8n7urvOAvg7wlPqu8jE6gvY7AVr3O8hO8KR+JvF6pJr3zGlS7R+xuvZGpoDx5
/GC97+hrPGAeQb1hzpQ6NQFouzn2jjsL0DG9ppvNvGbxJj2hPlw8Zo0zvWu/tLznk8a8juS4vFUArTuHqFo9QKkfvav7ELxMUwY8
zFkAvTd5lbyoNq88J8XIvHuKG7v63SI9K9u1uyLodDx0TQW9nO68PIamCT0e3YO9jxs5vQ2bgr3tuoa8MpfDPePdFj56+6W9fvsx
vdUlNTs9tbI9uyfDvVaqlr1er4g9OluevNCcsbwk9MY92c2POjW7Gb2rRwu9NTq0O6/cML0sJ4g8WnYxvWrqOb5suW6+HEk1vvpV
TL2YDeG6r8y7PNTZrLt042o9tLhxvO6Y3Ls9Pi07XqauPf4xY7z60Jk8cpISPWfbqz2lDLI6jydrvhh37DwP4i+9cs2ivZcMrzwJ
KbE8gWeOPUiGwL3tbgy+QBolvvrCHr23DCM9kItEPThgzL2RSx49j4t1vVg0DLyEvga+rPWVPZIctD2q3Lc9PwBtPewOoDzUn1y9
Wfc9vVfg3jw4Icc99voAveLuJjyGuLu93ZB5PUo9F756E+G7cY63PWjLm7wSUhS9XjAKOsshBj4dqSw92LlFPux0G73wna68nDyZ
vbxwlD0vCNo86OAJPk4KhDzWhig8VoC8PSwO1rz22Po9CMXrPNfQAD1SCQI+8DNQPbnbvr1nKXe89993PHj6MLxLokw9GKkDvA3S
QLwKxSE9mgaWvbEb1bzDnuS8LFyRPYnKAryhFng9NhlYvo5W+r04oEq9TkaovdzTyjxJ3Ju7ueJAvuImBr5BL3K89diPvcCtz72w
HjS9rh4RvQy9Rb3S6Cg9X1NPvMAR4b3Aq8A98hS+PSZ1Sjzwk4W8AzRAPVMF/rzSWRA99JTqvYH1UzyNVdm9zBsgvtpVQD1/3Q0+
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
"""),
    'res2.0.b': ((32,), """
/jOSvdT6hr2CVyi9LjgLPbctsb1GM1Q96xLvO4Aj7bzxtCO79VmOvBSYoD0q9oo6R+GYvTfrv7zBAyQ9W+/cvAAhMz1fqY+9916E
vaQSX73BkbK9JgKNvWELXr0F1GY9g137u2qqhDtlthk94lGFvGzTqzwzcES9qR4bvJIZGT0=
"""),
    'res2.1.w': ((32, 32, 3, 3), """
7OebvBiqvTxlHAW9hXvSuyHMETwyzoE8bXE1PZaO/LywbpC84+afPMiV9DwXlRk9XMINPRsWpryQXMS9JGNevWwpqbyKIiS9HPQD
vqDGyz0+yQI8WoUGPjqvlj1UV8m9mLeXvWxCobt5lUI8vsEKvZqzQj1vPdA9EjXLu4dkqbzrRow8HYqkPT2ed732dV+8sT7vOkRA
d70tJeI78UiEvSsfRzwLVT69yHVWu/qJJLyxkNk8Rb5SOyiouL0Vm4S9Zy21vQ6UMD2iKzK9Uduxvcr5JT5t/+c9QBSbvXmNUr0n
boo9W1VdvXUMhjz1TAA+CK6uPcEeC7yiieq9R3MvPkQlFD7TVg89SNfNPLI5qT1yHwk+WCA+vcs3Ej2O4wW+Un6xPRBOPD2Dtk++
m2AZvXCz+72H1xI9cN2zvZ3X8D0qnYq9oUsLPdLJNb18O1g9RFNuvZYHZz3gJWm6uZmNvVC4p70irha+uIsGvNELmL3ou4Y9BB1X
PqIPjT2A8Cw+9UEKvjrkszzpNbs96GnJO2APy71ZUAG9vOMLvd6u6Lx2tU86fkW5vcsS7LvtVvQ9T9RkvHQ2Rr1aO708wyW0O5Sb
mT3TeMG9aOiFPbt/Fj1xF+g8woIbPPO8dT0m1hM9odOuPLhmpbwPd3u9wQlDvaZEy7065Vm90aaNvd7d2rzfwsy8xIT0vBRwyj36
7Ci+0Q90PV6j+T3pvCo9nC/RvQWcoT0QD1++GiHnOgfZYj6vqRm+YB3xPDALGD0wttQ9LIR9vUeubj0b1Xa9EZ3LvCOVkLxrEe68
C1XgvTowBT5mbFS9xeYRPcUPZL3NY7C8wqVDvX0rgrwF1iI9nlxCPXukNr1xtYm8uOUlvnOgJ73GRn891xd4vfqxnj2kr8Y9uUnJ
PLMjx71LuIA9023uOwU4/T0f/tO9H/DIvRqJE7wlcja+23QAvJFsXbuuyoy996KhvZyG5Dxdfsu8761lvWreOr30a969o0qnO0gv
kTvUvNA9ciuQPG6RGTwW4EQ6BHI+vNb3Zrz9iQW8kFnQPQhLu7xh3+A6hSTIu+gA9D1Gb6O9B7pwvfD33r2uC4S8ZA/BPaqqDL0F
U3C9YJy5vdkVtb1DTZK9wYvWu1ltDj2qsmy9GvkMPaSVdjzSlFy8AyeCvPtD77wSgB493mhEPKHavb1OOmI7Ysf0PYGUzz0uWdE9
sEwSPtqRqz3cf869NFpTvH4IeLzZNWA85MMwvbIaF73gmgQ9Bn2xvSGwODzi6Z69OAD/u764wrxm2TI9ouuOPUilj7zJBo49Xgg0
PCwA8ztjV/w61llVPUlrfD1MiiO8FHI7PetsiLwa+KY7MxARPWJ5+73wO7y9O0uKPCMtfLzveEQ8b9pevXGl4DuYBUu9bSiQvThN
pL3H3TE8ZeylvYJJqTzXLUS91k7BO75E3ryWTtA8ryguvdWiyTy5P+u8nV0QPGJx1zydEaQ8p3EIvdAVJr3b4Ok78NAnvAo5p7x0
35I9Icm3PfJePj2EkcS9/5SmvXWNHT0JarY9ansOvSjygr1yTwc84RGsvAFQhzwGpBy93kwHPP4PCr3qEvS8JFSZvWWAPzwW0T28
oSCGvWTmEz2YDXw9nJdyPTs8kDvEcby8fI0RvZtpDb5mpX89oHHVOwTt5DyQi2W99IRiPejsLT0otek6bs8gvYAwWL1rCZO94ZPe
PJgTLbslLh++RFEkvW1PIb0J+As94KeBvQBV3rxwmd07zGVivJoxIr3csOM7L5xlPYfr4jxPrna8LMcVPOtAuztkM589xq9wPYzy
Zz259Sa9iZzqvEl0t72z7E07kXOLveVS5jyKB6a9laF0PZtN3rzMQ6m9LGxevOZtNb1vDii8tawePgiJKrykiXY6Cf2rPH+MErxi
ARg99sgFPhDtBD30ZD29dL34PGA99b1mS9q9VxMBvd2FAL3D3h+9nGO1OxUppj3sLy097TRgvbaAKryp6Ey92c3AvWV4Dr0jKlu9
e/MNvSaTArw9+US8Fp4mvm97Db7QxfY69UDuPdEvxj3fWty8U8QOPoSipz3IqVi9GpHovOVlOb01CdG9VNMRPPKlqjxsUsk94Qii
PWGobjzteWY70piFvR7xTjx0geS8Pr8DvYmhH71NTQK+lQ2rvFlx8T01ewm+ncSyuyBs2r2EfYK9wW4Bvmiqf72L/gw95uiMvT1l
CL0r/lm9fEMWPIweq737FDQ8PpqZPYL9ID2fOMk9cZfmPeb70D2O7Rw+7lGMvAzHUL4CJzm9wicaPrOEgL1pU/09BihVvXI2GL7s
ygU+hU/Wu7He6zzDlMQ8llVpvT0qnj03f4i8+FOovVe0TTrTg9i8etkEvDAUVr1fzSG6YTs8vfCTJrzbXQ+9itVrumwLFLyYFzw9
8AMOvscW5L0D8p+9t0RuPAFvGTr/mlG9hyukvXJXMz1qWLM8vZasu1L7j70G0Aa+jDiNO23vCr7KI9C9PfBqPIuihT2wYs699nMB
vaa8ibw4FtK8ndmoOwTsmT3g9b48F5exPQyldDwE86k9ghIivZ9fh7vYI368RznwvAzg6buOlvS64HUFPaT4bj0Nnic6PrhfPUo9
Dr44mC66jrWMPf14lb3j4eg99rEQPVVyujzlmfm91nmKPcab4z2oHEO4o/b2PRg5aD3tsQ49jlozvBQi7jzUuYy8oRCDPZB8jD3e
g0w9DLTQPfxPuTszhl+8HI5CPYvGs72WQSY8JxBxO3J0+D2XgJc9muMUPfGAQj2C0le9R7FAO/l2Cz1O9bK9UoJJvYWYiLsmUyg9
/CESPLqQkL0bs7887xYcPaZF/D2Nl9A87HR4vUKder1jors8rfkjveYLdL12K4i94BnNvXsIsb0OGR+8yIeuvWr+kb1KCEu96EVZ
vcqbpT38I0S9+HZ9PRb4vbzALQ69RcqDvZApR7yCPYs7lg7mPF9+j7yyRp891+BAvSt3O707LAM9zDAmPA0REDyncl68rYA6va3C
ID0/cVq7FwkVPG3OKb38Z6O8gcgwvl24xj2WWns95jg/vm1lbT2SrPM9OoZFvsX9VrxqVlI+GhzHPEFptjwSzxU9X3cxPRpaNjxV
2ia9S3Z4vGRhWbv7SPK8SIB1vXxPlD0tGii9qU00vShcIr0smj68sO8hvuEqcr37ziO9y0naPbBqab0zNYg9/kyivdPSlr0LJxw9
Ok+6ve6F5bzb0nW9D68mPauHFbt3DyE9fOMhvXbQ+L3/ZNc7SJ0bvb4yxL0klem81FtNPdLjcD2hze272ytmPBLTK71t0bI89BBi
PBtMWDxgV4u9ZP0JvhIgFL4nyhi9RAX2vdyZDT1bVS+9Bnlovfzjtj3KGpG9+KOjvfxHXzvtaAI+kYRLvVc9lbxMXBW91HxWPiAu
rT1N2d49PgeIPX/MKz2oXXc9nHvSPSbbQrwoCnu94p+DvPzc0b0GETG8K0bDvHKtjb0JBIU8nDtEvZAWBDvg4XS8KtQ7PUshDr0+
s9q8sCB5PaLr57xHz6G9Qp74vChOhL0tjYu9P8IAPRn66ryl2CS95lJYu6t8nbyl5gw9Xz2BvSmWDr6EJVg9uhcaPckcGz2V6no9
9EriPSIZmj2F/O68IJ0+PYF7iz2reGO9QBXtPXgKOb1Tcj49KOSMvX9OW70zkbW9pUCkPGBLO72LoZS94PXrvB+4zDx2CrC8rAcG
vb8HBT0j/5u9sNmIvRK+ybz3etO8cK+cPXvgoj0cIIq9jPpCPa3Zjj3huIA8HQtIumQmFz1KN6m9LFGwvD3SirzLH6g8gTjwvca8
pr1N5BI+/hR+PM2Mlj3KaDC9HvhFvqGajLyzZj09u2amvQoTBzuaV629MKKMvTM8SL3OujO9NFr+vErOeD0uhI09hjDSvIrT9TvP
qI08s+tdvZ7LkjtPLJq8GzjtvAyoEb3fhly9yheRPXzdJT202LK58zzyPAAlf7zUAMU7LusqvgNwMbtU4kg8l0XOvbjVR7t1dTE9
0o3QvGB91b2XWgU9KpHCPQdAoj2oRty8QtkEvBNhhL0cFJW6urKovMDhJT1T7Uk9MLmjvMmbMLsTxiW9ogmVvVhEaj2SbOu99JQz
vZbGA7poeTO9iny/vNU5pj2U3p88I03Bvf9p0T2oZ0G9Lz/bPZo7Eb7pkgM99rPIPHyBRr3TO5c8hmVvPQr2CT6e6Co9PxBfPeXm
nj2+I1a95ATRPEzfwb0lQqO99bYPvSKWFz3w34C9+1jsvApkNL0Eqeg9aBwOvVQG7b2a5xK9OosQvpwawL3W+Sm9IG3JOBogjj1Y
n508WPJ/PW9Yur1XDpM9zr/ZPdZPi7yxdG279i5NvcAOVT2NjpC90uaZPfwYzT3jGFO9Q11CO3nMiLySlHS9GldnPVtINr38HBq9
xIjAveyfkzy/HiC9rijMPZQDrL0+Qay9WSeavOa36Lyircy96ayCPZLvcT3WO6W9upRpPWZU6rwK3/M6mP6DPRb/RL3fCqm8sxwV
vQCghL19h+68h8mFvLnNtrzlVcg7S+RVPSuSgz1p4jq7K6QfvWNZZ73F22m9E9W/vE6CC76AIcI8WoiNuwHQkz3OJoO9SbAovXn4
Mb4Esdg97fD1u3Ypg7zunka8DCScvVGmKD1o36Q9bc5vPC0aXL30jhs8DFtpvWxC2D2UqAA77eCyvQWcnrv9QeA83TgbPMLetLzC
wV26tbKgvdflLz77/i68gO+EPR9vybzYv9O80ZHmvVZMHz0nMt48owmRu/AZJ709crs9EDSAPfz5hL3CLe69QLFHOwCrHr1I6tA9
l7IuvYune7v8XGk7lXu6vOuRDr0FluY8Gc+wPJ77UjzTbew8cAgZPriH+D3tSYA9O/5dPbpEDj1OTl496P89vSIKEz7sBBM8Yv1+
PUG1ob3LPkK9+37RvdVoW7yNUAQ+a3oDPr7A0b3/io49jODtO6Yrrz0piUw9vlSXvUYYkDzCod48x0KdPaZ6hD3NwhG9BohYPaMG
JD02nLW9UykEvoX6+rwECQg+QjudvWqdP73MA8E8NXlHPVlaTD3s7jc8/ADaO/aPSb32r0Y9CNIuPQ1q4zvWPre8jkFKPGvKyj0f
QDs+TmXEPSPAbL7WO5K9NB7cvF6fzT1yuo49VtM5PVIj3bxJmKY95ICZvcBayb00za09bXgVvK4QnzyG2Uk9BwhUPnh7sj20KRQ6
HJAavQlyXb0NLOo8vg7WPKWoWbydL0e9UiYHPuPMM70wu0o9BKvmPV4wlz1GCzE9gsxLPTs+bL1PBMg7bLSovT422bwv8f696ipO
PSrtfT0lMLe9V9YQvCbohr1Qouq81Dc3vstmqb3SY4M8mMd1PT4kjL2WoVM8kJPUvNa1dL4G4NO9nWqtPQoJvT35SLy915sPvB4j
sr0Eo2k9cmxMusM17zz3h/C846RQPfMBIj3HF5Q8tDPbPLGedrz4REs8G0kTvbY+Xj1vIgM9aCC/vbS2uT0Jow09nNrHPEfP/DxS
v+29mYbtPCAnFr7288Q9CGIJPn3AiTthExo9ekr5PKmjTLxstuM8u1XsvWa4i727Oyc9R70BvVhtybxRAa+9fQXvPPWCmL3PCiC9
zTD0PHD6hj3e5pi9NfFUvZn7cLxWSrS9jlQjPZVEDzzeIR09p5pIPXr5kr1Aut48tN+Bvp45ir1B93+9baJfPWKbEjzSPB29yAQr
PXiFdLr+TVi9xToxPPwvH77Y9TS9DPi5vUPJ+D2u06y9mKOJvRI94jvAFjS9LMsQvl0ypDwjgp09HVhxvBSyCT05Hpa91MnTvM2d
iT2h1QG8rl6nPQJKFb4z9dq9WzeMuyjGO71iQUa+NGfCvVaPZb0n6qE9TJQwPAXwu7yS8mC9Zmnsvf9/Az1yHK89OrTjPW818zwL
fIw9MuHNO256kL00YL29gLAkPSIwT71+iZW9Bvwnuu8Jy7344es82u2EPPxepzzuuUG9qCNWvYX+ujyPNLG9oB5rvMG6mjzqlOc8
ALiqvIgws72GXRg9ikmYvCHVlD2SDAc8BG9ovNUapjuqQc68EWqtPDKKcL1z8bg7hbwZvaF/DTz20IS9N8CWu7gcJbxdbCy8isIA
vqx9br48TFO+9gNIvfIvlT3kp5y9YyWvPdpEnT3OXg++OugNPXIb3LzBrci8nV6FPIpowD0Ct/E8m62qPFPoPT3t7f28J+YAPV10
OLuebOk5adJWvd612DxLwIg8ocmtulC5wD2FKcs82hD2ve6yDb3l2JG90TILvX05P73Vku887rwTPcqsKDzpJvW9EtBvvQTZVDmP
Gh+97tqkvXOC/TzwdT698E13vWaFN71q5xc+y9tUPYQ4Ir3epyq8It0jPbwrBb2UK2G97/ynvJY7BrzgkDk8fJKKvZkJE7xu2Ls9
cK/pPYNIYD2+wB0+sx0OPY+ALT3ms4o9Or4XvbaAB778wMK9SvaLvRV5J71T+nG8RfsWvpqlS7zz/Q2+bh6RPW5YEL1AbMO9OimJ
vZfFn777ia49/8p/vueXxDoMAeS9fkP3vaMDGz7Wy2k8gAqMPeZeyLsdswC8NFgCvs7wEDvmg5q982E8PlYcJb2W1GI9b9WAPtrG
gb24qK89K6E3udaJEj7JqP48zJPcPCAp6z2AlDs+kO0mvCH50j1gFja+Lm44PUJUMj24FMI9NzYyPprf7bzwJjm+TlvRvIU3UL58
HYG8GT3ePfbQ4LygL8i8MrtQPkDLPT0U4B8+mumbvRp5Tz018vU9E+zcOj743r3Uce28x7oNvPIvxDuHsdQ913QLvbZVi72uths9
sXZLvWHAODwDKom9Ph0iPSnQhb7lkaY9fyGLvbxNFDxLbX09UKQ7uy27IL4cFOm720qQPrN+W77qLDw9CjTivcrd8j3lOgK9qNS3
vc0Mtzwph/w9YxcpO9kNxb0gVQs9cop1PSneKT7/NIW91aksvewsEr4Cuaa9HSIpPc4axzytdco8293KPMjwwrxioUq8BlYkOruz
Fr1Qnm09iR4kPrnEaD1OCwy+47gTPfRAuD2PAxU8BJAhPjy4i71tzFG+3AUZPvnfsr2fENS6bbdFvEqZ4T0kzjM98rzEvDPSB77V
1VW9sg0dPVteNb00/IA9BVT2vCJUAD22LoW8lA5YPaWR1jzWYfE8iz3mvL4hvrxW0Di92xFxvSBFgb39BQw9c6lUvaBsED1cE5a9
d+ApPo5wvbyR4ta8rIkWvIYgpL2NXIc9dfx6PPospzl3a7y9ibQfvYZg37yJfJQ9aJqePDq4C75dpiy9FiUjO/k4FL2Agym9ce4r
va/djr19ih0+O7vYvPY+Qz0IlF0+PTy4vY6esz0mEgY8LbczPcXPvDyazyE9nUMIPuL/G72BoCg920H2vTxmZT1yJQ0+OIAkvrPg
nLulC4C8JNHcvGK6w723KoG7smq+va8r9bwVbaM87raLvUxOrL0tTwk9dpavuqTtr7yNrsK9PsiiPLx4Fz1Ga929lqRuvilhJ72G
Fv+90rQovPiTn73pzJy8xRF0PWWvR75wZxq+Zvv2PLvm1LysHC09EvjIO4hHnbzSlsw8PPSZPU7R2DzaENc8iB4FPScqBjyX/Z48
isHdvH92xbwcDM28KXKdPNKSRTz0Z3K9OT7tvTbOHT2+g5w9jJhGvZ5yTr1/jZM8ifzIvSBDM75D7IM9Y01/vTbMiD03LcI84ug1
PeAalb2tfyo92T7APPzX+zwD+MA9YCDmvdQymb0Mx/6895zrvDfVxz3k6jo9zILLPVMejj14eqq8KMAsvCHt/Dxus6280vo5PWrh
lTx7FY89aohBvTq8ez1az1q9cJ2YvNx+572yyUy9DYTFPNMoxTw4/pA9tgw/PuV8lD2FRqK9xgOQvOo4+7zBEC09PTW/PEONuTs3
BoK8cmwsvGcTiTylxds8l6URvdThp712yQk+ZVYCPX5ysr2iQk69lG8MvS5ibL2kmaS8U5wRvmx4/jznz0K9rXJIvD05Ib5LHjM9
tPkJPd5gAD5fCY27MG7xvNClb72g7M6764MUvpHxYL3MgbK9e+JPPfBbpz32CZQ8s+qSvS3ctb3u0RO9qfYOu8dNz71Inf28TYm2
vd6AOj0cTZU9FLt4vJdBZb2ZmWk9CcYbvd3Z5TxNpI68xUmjPQaksj0wU/49073vu4o//r1/xrm7Lw3HPN7NtL3mHfk9jh9APd2t
hT1pPfi9WVdfPbOqc71ASvE9+YCJvZKcNb5E+JE8clzVvbFop72gXzM9MMgKPgNHojv8aC89gJQ3vdGQVb2/N7A7uI19PY21Kz17
SYa9qK8qPpCujT2Wlhs84ClKPSUOnj0+POS7z6K/PbqGPD3ojag9Dh6NveiWqj32QGC9EuDjPUcF9r2bQEm8mUeHvFhRmTxHox29
6LETvCaZ1DwUYy49QI4NPkgHUL3nAgw+cvJUvVvPjb1A5lY8jPSZvfJbJL1jzDe8fBoRPa4uyzr5o6A9i4PTvdpcgz1qe3K9hPtv
vYR3gj0paXa9kaOLPE4zjjx2GA09PpNVPc3NJjzZ+6A8htPDvbP+8LwOo7Y77gTuvVjQJb4aLPS9CwciPX3ijbyaymM9Z3qUveab
Dr2Bc+E784pLPQxXKjzl2Pw9O8mIvERSQjvOdwE+LTnUuxzrKDzoFOk65eAwPW47mr183Ow8dQ1SvSIH3TzCHN88YSIBPa8WnL1a
2i89OJ08vCJbOT3y9qq6xBBQPD6f27yFdPo8CN4HvmLHmr1iWxa+pn0pvo3l+j2ILfI8+RMavWJq6Dyc+yK7MxLovfPvPj1ytro8
9mK+vKYzPD2AaLS8q8+lvcZ80r3SC8C9+sZuPIOblrx02Y68wlRPvUjRgbyGisW85CBtvOjK+j1bPZ292VuqPKlWwz3HdVK9UEIj
vfrqkz1w3E29JZbgvVwgDz5oWFw7pRotPdLOJ710pX89+MeKvc+q5b1qeWE7sxaHPV18nzyhP4g9SHFbvcTcNb18u3a7bgwdvZvC
Ar36kI89owc/vXa09T1UKU49CRiWPTwqqj1m4UU9JCwOPqGQgzwa3tq7Q7/HO9IMJj1YV7k8TGo6PWvOOb1N9hA9I1yMOrIZnLsb
KYO9UrGgOUrscr1t2i89i0WgvC3BEz0FPQG9T3GgvENJEb3fCIE7QUu4PIdqhr2ihe48EAfHvEKn1zxMeDq9kKruPLObQr34gj+9
rosqPooYizy/Ls+9eM0GOrcC1Ly44YU9AHNAve5PyTzU1VI961o/vSpiiD3x67m8rMANPC4CiD2wuKk7sMalPPQhebyeLPO7uIRp
PTxAvjxNGsW8N9ETvYTgQD0omgg8eA5RPZ42cLwkGLO8v1ntvSA7Tr3DOgW9HAg4vb1RG7xFvwY9QOvHPX5Vz70hMFK+ZarXOYDr
ubxKYiW9uU5hPSlY0bw/rKQ84h6BPE7kiz1TIqu89TDgPEk3vzrIIjC9RdkNPqPIIj1ohdy8kGAYPjm5mrtImbA9JxgCPNIKkD14
oHU9uzz4PHoZK74kGyG+OMOnOzwSpz2S7Va9fbEQvRQP/r2RqAQ+3AHKPS2pQr2emxc7jy7ovEqLrTw1jpy87jnbujGlFj6TSiK9
Im2uvZ+cZjwCn5C9vKcGvn0Gs73EC6M9V8eSvS/iED3OBiC9f6TdO16lrTxzGPM94PvDvEhBpDzRVJc9PCUWvV6/Gb2o5nY8PPIl
veSSQzxshfE94Bl4PaS7bb3ZT3U9GhSVvA6+Ab3vEbc9tGwgPZ7mXr0pVIa8utpHvTypsL3Kbws9DtGgPQKZxryoqla8O+cbvaoj
T73+OTS9VQ3fu6ZLMDynMN882FmqPV1NHTy05sc9aPK1PZefCL3CT269QGkaPhh08Tw6Pfu98SudvGgsgb3yM4k8KkhIvTi5GbsF
fzM9lgQBPWHWzz33t/68CEtRvf/lDD1WojG9mh9cvtIw/rydubY8An+YOluTxbw+X688/K+NPHaaqrtJZAK+x4W6PMzgrr3pMgW+
MlIFPsKVlr2SKT08UkcRPATmLb1eGaW96jYNvJOihD27TEc9F8yHvEUpNL0YddC8tpYBO3fYf7uDqDK98phZvQJI8jwh7OS9ZWYM
PLjwgzzmouC8sOm0PeEnXb40rWE9zALJPfDXYL1yblk8as66PLoMqjxotrK9feszvhfGGr34QFs87p3gPErVYb0/miO9KGQNPXOl
XryANfQ9Iivau2e5oz2ZFg69F7Y3veEjgzwikAQ9ja7qO6K1Oz1nsue8ELFWO7b+/zwcU/c8Kq38vYp0eL0K5jQ7ynTOuyzXh7wK
/gW9xwQLPvr8hD1JySE9e4C8vCr3Dr64goU968wxviiEx7uqN9u6sxoLvMEykj3OBay7uq4ivVpDsr0P0Xc9+BIAvOKMND3npTO9
BlbFuzipfz1ycaQ9XP/rO5hBFD18v9e9InNsPIaBkrxUO1C+FZWEPfe7Ob5NYeQ84EPKPSCUJz2Vi629jXehvVabg70O7wu8mu1I
PdHmBLtc84O8/e+SvNQGBr0ub6u9j0MVvG1Cqz2s2bu87XUnPQzCBr7wCWm8Ank4PX/eOj2svKs6YP9sPZFQbr0Efog7JlAJvhjG
Rzzu8zs9oA5cvQ/UmL314+O9PdzMvIgmBL09cFs8xZ4TPUPLEL3azoK9MkFKvdqvLT1P5pM8LaYBPRIwKr3jB+870GDNPGa9cz26
KEU9Lq+GvUwrez1NXV+9S93ovRO2MbxVUQs9mrTjvezWBD5xreG9ikKfvMQywDxb9U09IngUvajmo70cUiA6QraKPTBvgTxF7568
t0FvPINmgLzLJwE9FkS1uk+OeL3OnVu60xaTvX4DDb7xx4q9bhCfPZkrbjtS/pQ9fh/rvaiCub1kw886wF6lPHcrQD2Fnsg9U5mR
vLPNTr3MPTG8SBvcvR2vlT1aASE9uNoZPu9c5zxmNug9bs5nPZnjXT24LBU8eag0PZ98qry4o0O9hdcVvX02grzLvhu9QrSsu1XW
a72e1Vw9UtnLvb+gaTyUPhu9/47zvLqSWr2LRay8gcKuvZkJnz17ugk8zIfNu8FBwr1dQQS9HQJsvWm4VD04cP49B4ILPc+iQLwz
CxW9/v/vPQiPeD0bJc08OtpXPXRbkr1M59s98sp6vQBcX7yYJEA9/La8Oy2xdL0KqUk9ACp8PVa727ubJqO9jotmve4koD0JNRM9
27KBPQD2vb3s1Tw9O27QvOLwzDzNXby9ULb5PS90D76WMgq+YDB1PAyW8Twb8Jk9w/sivhjUDj5kJ1W9+zajvThSq72Xm9I8HyCp
vHkLYjwYYqE9GhZqvUj3xr0s1h8+45b6vAjGU73yd+E9aROXvb98vTo+b9496AkbvQO/Pz3OMHq8YsBevLa8czx7RAa9ATBjPCuE
er2N96C9Wa89PVLXRL0jCNO9apiKvOioIbyrHfU8QUvLvXEXmj0BoCM7qRW1vdZsgD0GoIm9Mq0TPX5dRr5+74y9vZ0YvvRhGTux
/E08DM3XvXrB2jx26Ni8de3MvRil6TiajzM9F32RPUQ+izyMIYy9OJTmvLJo3b11sHE9XcFDPb9Qjrzo9lS8bv5NvfaXUD1vDmY9
M2SBvAwoNjwk1wO9mnPsvXVqPL1QJ229ttH4vEEJPD1BTCq+ATVIvv1CBj6Gk769thwvvrlgXz15COq84KVVvQoqw71e3LG9O6IP
PlPpdjzXM9a9S3CiPKNyMD3i5a684nFdPQ1OSL2NDA09F0VFvTw0q72oB6E849y0vXkA0bxgWqK9jdF/veM/Nr3l/ME8buhpPPtl
kb2X7Sg9jx/APcyGr72OOCc+MMKku6tBt73q3yS+iibkPHMFVL3FYha8G5KoPbSTSb0LHtU8enP3PJpcAL5YoLY9xmuBPRHOpz3I
85e5sYw9vYw4yDxlv847rrccPT3uN72n5KE8cojYvUojlj10Xxu972aKPClf0D1AkQM+7MyMvUK7T7uX24k8oh9CvX7ukDwXmAo+
VR6EO4FPhj1yBsc9kuR0vG9Ffr2sTo09mTxMvWSXA7wRGBa9cnV4PUkNiT3j+7C9BNVdvRPplTzspQY9eCpvPZqeaD2ozqY9t5zu
va85UT2ahis9FPPFvDMjxj2UG6G9iW3Tu3I/jL2rULk8YtbEPTi84TpI5O48MsW7vGwjqD3u74G7+HUGPcCDSD0iUVW9KfKlPAuy
Uz30wCG9TRYDPYVsFzw93Hy9FFFRvRNKRL14JOG8CH4CPRqa0j1QpR489phcOy1VmT2OG/G947dzvdMSr71pVwo9Yd+0vK9XTT0d
ZJs9SmUzvFheIr3rsWC6IMCivVyPfTtOPhe8bcQXvfgBvTwuLhk9XsXpPT3smroUdFU9zzievTNzSb0wl1c9yCBavvUI/TpS62m9
yDMlveCmQD0pISM94NZJupkROb5MdK689BQ6PKpaH71vPbq8KH0SvlIqJzwGYYK9iW4PPR/Jjr3mSGi9h2j9vJ6zrLyp9ic9Lht9
PCxhPz3ddhM9DUBcPboBOz18jD07qzgDvmDvCDnO5Yc8tycBvksGg70W68K9BgEevgQ7Fb19r1W+eRN4PU4ozLzkINK9rBwFvUQ4
zL3pcI08oxzkvQJqjj1t3SU9U4EkPtIMmj2AEKc9mKibPcqPibwKlhc++DLkPYsL0DzWcrI9/Y7MvVpqVL2MWfu7Y1HjO1yx37w3
mQa+OvATu5RYkL3YW7+8Cq9OvR4jMjy2c7e9aDJ2PM64ET1APK09GQRLvViCHz0lyLU8gIsePvIIbz2ksXa9fPAUPgbPlj1w7Zg7
DptnPgDiY70tmV2+nTY5PDx7Nz6GYa69/T/Hvds4FL0kLcC9B0bYPa0nqT3imMS8ANlsPVG7qT1wOFk9a2McvVfzmrwXYKG8J16R
vCtoGr2GiQM9fLrQvZI8WrwVkPW7gJ/zPNn6Ar7VZta8CFWtPZBpGr2HArU8Ft5dvReDG711CCO9VKRsveBLQbum8569j9LiPDcM
ojwHQyo9nkiovEiSaL1ik347I+4mvmPwPj4vJWe+qPt0Psj1VzwgM3k9ePB1vUQ/hz05GrO8+zBmPX75qr2dhMS9j4+Bvag9zb2W
8h6+lcurvJSZWr1RDjg9EROTvN2/Fz125EY8ypKpPDLgkTocm0y8QjVrvaBRBL0w7QI+XHfQvBBGAT0uobo9pkz2Pa4S4T3eF2O9
ekZLvp43473AoIO9UGqtPSmOBz6MuWC9W8WZvJp8E77rP5+7wzBCPUQtiD2LH789LbCfvU5PeDx00S294QTNvDLdPT1oLJo93z1A
vP8azjydDxo+C3oCvFqnTL3yi2Y9NeKhuwp/0Dv9JAa9nIH0PPkKjb1G3549ayfmvdprsrz1ht88EM8ZPtt0Lr5AntG9ZWg2PVQe
cD2E9d+9fDGDPG+s3zwuS3C7wr3VPDyAYj1J8QE9kZmFvIf5IT3WAcA8EgpBvSDJH72ZnIU94X2IvUCKh70ImlA9ck/RvVJ0Lbzo
7Iu9IDvCtixcEz6bJS+9iOZivbpVOL0uhLo8kg+AvSBLxLtMMWq9IMxavUKzljwdJBW9DBxVvagA4T1D5He7Nj/wvfrdk72VQbK9
9idvPW/c3D1yIXa9R3PNPf+rC72N/5c9nIwZO408hT3Rsgw+dKhNPfQg0TxZKO69+2McPLrGsbuehIO9YK0uPfPfmL19EXA8PS1f
PX3+iT0cGtS7rdbdu9NDQL06LhS9YFNevbymGbx5AW89/lWoPLFyxrxanj496rQKPTRG5zwqcic9qN/ivafjCr6sTRK9dA4uvnSh
3LyeisU9YJnSu3sAAD7Z94S9NMrAvI8/Qz16xYo8dN0ovZWaOTxsOzK9L3kIvPkc8LyD/oA8neEFvdz4mz1H5zK9GigMPp+fD702
Sec925oXPbYTJ700mbM9ybV5PBWBp71R7Pq9b1i2PQ9mEb4Qtya+5f7Pvd4f2r3MflM+yF2Lveb75ztvtrY9+xRovK3n4rysJ1K+
GlMTvthipr1I0PI8PKVTvBBTD7ztJfC799/3PMQY4Dylhwc93YWXPNcGFz2hC/68fJ6wPbFEkrzbY5O9S3zfPTHVurvKxKa8eGlp
vgaBPr4glGm+5H3jPZsR8r2Q0Qq9FAaYvXDxgj3jHXm7P3/mvGOEAb7Fbg6+k0FLPW5oMbv2jA69RolIvjLRlDziSKs9gK4OPvB6
3b0o/lc9ufUfPo7htT2oine9zXo5vtjGlbub5RG9onmWucxh0TzoVqa9OfnBvbHKPL3wf8076j/XvYK2Lr2oTw29mf1FvQzVx71r
dw2+xOagPRVSLr3mqS4++85JPlQRDL4Kt6y9ZFXXPbo/Gz7P/RO8Eq3OPa/XxbqIVmk8r2dDvDYEID2vdwc98HKsvXCtoDw90Rk9
t+lBvVNnPr4Kcvq9nt9vPWRZlzy8aYm7TqWjvVDzc7yyMRq+xk8KvmqrsL1gB4G95sKKvcppqr27Rfg8/JApPQUqlb2JkUM9IHbP
Peg2FL0wkiC88c27Pc5K1TxW2Ne95t3zveIfi70T+JK+gt6JvNMaf73oIz0+/oOoPcDD5Ly2sDg+hoHZPUziDD5PogE99VTzPNpr
2LsCD6o8aMR9PYCFvj3o4TA9qGZxPRi7D77mjxC9YNXiPCv0JL2UF1g9g12CPNZ/mDy6UQO9h5rPvO69UL2B8eS8QqiSPXGkdbx4
KJ29WAMTvkxdMj1qJJa9Y4TDvRgvVry0kyC+91ODvVSf7bw0Xe29TOr7vPmZd71wwHW9mN+CvYjFzL11fb29g8K/vazkRr2F2kI8
tHItPUVEhDz9vj47QCxDvexAG7x5K4u96EjPvLxePj0YGZc95lFMu+wwaL3bOqk9asJDPfAWEb1Ch7s9hwQ2PEoPAr0yz9q9lNnM
vHE4yL2258y9/idnPZL45rtWZCq+2v7evcxgA73A1cC90iMavUJb470QjPG9eFGAPW1nLD5LkqE9vGtqPWm9vj2foVW9idYSPi++
5Two2sC7pSH9PBpRBD4vaYq9Q9qIvcwJIb2HNaa9/YDmvTPUgD1SA++9lmsqPndVqj2nT5u9+HVvPcNuD73sxCk946ZMvR0D+rtJ
nYy9qc2uPAB3IjsKdR69LZeLPfJwWr062k6+2QZEvqp+ML0HoNe9qTuLvtiwq70YnR89jWrQvdSLTT2cQtc8crK9vaDv8D1MREc7
odhevcHCTbxX+4Y7m8IivX2ye72BTim8eUQkvGHhe73ujwM91b+svRw0Tj2h+h08QXLyvAh4DjzqOUi9K0SaPC83xTnBNys7WNSA
Paj8ybz994U8EA06vairk7zObms9T3byPe1RDTxkdNW96rZsvX1+Lj5wsiI+loJzvB5dQjxhuwE9uWdPPaGNJruEv+e8pMQLvWRf
n7yb0za8EImZPdKp2byUzQW9ob/0vILCgzs5pTy9gWp2PQxtpDzG4Mg7Ox0OvAXSMjx6sMo9GfKSvUNbzT0kJGS9Pst2vTWgUDzM
nvC8ao8yPe4bxryw2rs9zqmnPMM5JLxdAtA8AYqvPSiVwr16tiw+pa2xPFMIZT0DYSa9ob1kPe0WJT3iIks9ppMcvY329zs9FDQ7
gs1SPuY5qT1F34o8WQ2kvWZWID2JlJc9akayuo1k9D09M1I8HDT9PA++ML1hljk8BO5LvXK1Or1lLqQ8lPblPdMmpj0YtXQ6cBEL
PEqdsz0GEB+9MsD+vCDznTyUQSI+LhFTPbp1ib31Qbs94DTwPfbn1D28ipG9IlaZPbcC6TyX2NM848sQvdtqPD2O9hg+9kTOPNT+
3Ty4QqM8+lF2vdbULDzfsIM9lLbBvVjGlTzqwa49ZCAavdeY6TywSyA+135BvjodKL6POIG9xhGtvaRKpL389Cu9ASBLvbyA4buo
GKg9opnjvN6+6Dw2ou465kyWvTMuO73wUwq9uh/zPTZFBz5mQqc9iKKSvSujY7x+wCY+srsxvfyoVj27o6u7fYYqvTGUrbvjQgs9
VTgdvcUxw7wr5wW9BgoxvGhLFDwFkoM9nmxqvb4lVz26kpQ97H/gvASaiD11ew89jJqrvdRsIL3DJ3a8zKTWvezpSb2UxxC+GBOK
vPQaxb1pvr09+zUjvspWlr1oq389isfXvOsHJT2oZRy8W3l6PeKFDj5R3E49cje6PcS9C7zAj0I956eAPUVAhj2NS0i9gbdMvdiX
Cj1JWDi9i1hNvQNkTzyZf6E8I64xPYagaL1Y0o48+FUBvfMGkz1mMc68QX2WPChwOL1cXp29CtYtPblAkz2EYqQ9JhTYPdKsrryc
una874NIPTOmYjyZ4MM9GlgzPXg0jD2Ew1q9WqybPZdTmjyChrG8+DBNvLhNuLu4NXU8psacvarKDjwv9lg9AcEVvQSN+bsNZ9w8
MNZqPewZqDqcmqA9ExdCvEYSgD0YBss8gpMovUKb172ezCm9ambEvJQJUz0uORO9OTECPrmlOLvcmrc9ss2PvU0ouDxutos9irPM
u4aTqr22Tm+9kC3VvKX4DLsKw1m9qfZfvWJBQr2/wJW9WQsavZxShr12Ehi9DfxkvUMaFb2EF+O8mE/KvbqpsL18z469ufTgPOqJ
8LtBlQ0+eSJhPfCuBb4GCHu9RiecveWf7z0uRQw79OuVvF8MZ71V3F093D6/PM2Q77u5LHa7nBUpPDuLn7y6XxC9gEmEPRjLGL2O
Qdg9uujpvI1JtLwpON29pUMdPYbxS7zrTXs9u7CHvUEap706HdG5UTPUO5d6cbxeFCe9xJOCPV2on71JD9A66KogvScISD1SUTS9
MjBQPWBSGz3lIG89AltwPbLffT0piqM7ksNnvNHqCbybZ+E64A/QvLgRwT3dApa9lbYOviWpI70Cu6C9+xbOvfTr4D1FBeK7kgzn
O7g13TvxIx899r4iPSHMGb03A42977H/vEUoOj1GARS8nJt2vVK2BDwNkq08T+mhOt7fJ71PFWi8aS0vvepvQD1c75g90oBJPQKR
GT4RpZw6y+eRPe4aPrvACDY98leGvegKuT1K5aO9+SoPvYIkyLsRbgc8ERZkPSDkkrxWc3U9gN+5PZwe+juwYY+9dGSCPRCgBLx0
4YW8WzU0PQO6Z7wE55s9xSCEvakhoDyvlog9X5zuPQ/BqD3ePjC8w3qePWgDwj30jA29n2BdPcq1Rz4ZhVo8sFY3PoUTDb73/h49
kl5VPacoRjzTqck9yjSqvcDWTrwRXrM9pCOgugqzJj0S+ks7NjXtvMPzG7se6ba9+qe2vWD91z31mpQ9SsDlvD6yAr1YmQy+NSkb
PPTFXr0zgrs9F4vFvRTtLbyEsiG8dVS6PHJf/LppnnE9HTMXPZQuhzmVGNo9pKq4vd1HtDwipQc+kkgDvqQ1UL4erVE+aeQMPhFY
BL4yaqm9bTv1Oz/imTsH22+8qQHrun6XqLs84Aa9wAoFvCP8r7zJxcc9NEGqvfX4Eb13AKO8jo/BPdaWDz1Iage9Y7HJvEP3rTzD
9xs9MJ55vGpH2j2yPAQ9DCHAPRUGrzw++428wNJKu6v6Er5uItY7BVwmPFisBj0Ftw69cSW+vW1+Kr3Kqci9HmN9vQLLn732UgC+
3F2AvIQHhrzsktS8CNX8vfTttj0Nipq8uT0yvLTkF754pKO8kGAPPJabs71D93m9uL39vHC0q70k7oy9aC0DPtB1A77tUSs8DJOf
vTOOQT0S1Aw8gRuDPFYTYry27Ck9cEkOvNcvPjz6R7G8GpcePZmckbyk6UI96PFDPVpwHjoc9S4982k1PetW9z38Ph08Etc8PcMB
gL0Rr1A9ZTGgPah7mjz9PBO94UzRPdRTG71gc069iJaZvTh0g72RYVY9R+hEPKuwgDxNL7W8/A5sPdzEBr2uEa092/ZwPZny37sc
TxA8oBbSPFh6dLoobkk9RqN6vchaQ7swzAq8Nr2LvJYrpr3LKs07U7P3vLR/szyxgmW8L4YPvfpm57xEtB29Fr+MvTJFzTxKr3a9
tzetPVyLj70UUvg9XoISvRdR4j3fF+i8NJYJvZAqqzYsJ/y9T2U5va6L6jzEyoa8yeDAvWYP1j3K8gS+EDh+vR7jvj33YwU9QLDd
PaVwOT3qai+9TIQIPTxtB75WRTu+8kpbPVwIsrwD34+8+7PUPRLCz73XmS09FIaLvUCVlj0c82s8qnOLvdi6t7wG8sY9FkFyPPBn
pbxoamu927kNPakRmj2eo6W8XRLbO80UaTxrd+09KpqBvXFolr2y2z09Q0iOPYrqa7znkoS9tp8Wvmq2Lb3Z95y9NZoLvdsigr34
nIq9qFwavJhiBr1oDXE9yjPzvGwR1jymZJm8j74GvePKBb0mF2o9bfUavb5Dh72neWY8WLoJPH+vgjzu3Ui9AnFdu1ZhsjwUgKK8
+9zdPYlzCb0DlqM9O02yPVyXvb2R1Si+1WAgPQd4wru5cUW9/vtrvBGqUD1GGuk8F5dxPfd+jz3WGVa9lwQQPcXyqTtKYq469DMs
vgx0ML0dQEe+Ts0Eve4Krb1odXy9ZuK8vMTFq70ZOFA86cqQvSxMEb1WQlO9BwHQvUzfpjyPKqA9u1rNvIGRKb20myq88y4JPSTS
Cj1idpa8TiO0PLhPNbw5k/c80njqvO+2lT0czFY8tEKCvPFQwzwgBqc8dP1OPEHmgr1rdNM8A6wdvWWahb2oqNe9moKWvRa0jb2v
9M+7/oX1vN0ZgL2tYhS+VAQtu35ilbtCmvg8mldkvYrDRb2kIg49NC6LO+QD8r2h0YC8Zlz2vUCVbLyi0bU9+qZAPe6YHD3oQTm+
/evCPbHVRz3Pxq08VoDeu8WTkryQLpo9EgMBvVn06DuTnwa+GFQDPXCiID3r7w+9rraMvVJM9bxIkoO7OlF6vaGojjxML+y8D4jz
vXBEN72mBBW9gKxwveLlhL3mZfg97BrCvdEPMr1l/bw9hAkRvpwwDL7zSRi+fV6VvZASdb2AOYE9EMoOPfCNMT2FfQA9J0X8PNQD
ELxSW186Bzr7PGXTGj3q9Iy9zMl4vUYjJzq7dSE98wGrPRAGV71FfOM8+BdAPY6edL0KevG84NPDOxPbHz3bcH68iLWkvEFarr2F
DeC83ZiHvNQigr2gifk86XE5vfhjCz1et5y9XdjWvagixLwcdTa9mWkFvboCvr2Oq5q7GkDYOcBs87vlHr68dZMePiRbiL4BJhM9
LpLPvaAZFbrEXX69RHQVvYtaiDyiz6C9sDGIvOi+srwEU/s92ppSveAzAD3vmwy9ErM0vS7kOTybGQa92pLJuyI1KLy1IYS7QOi6
PHYVbL3KA409L3YUvNRxu70hKXo9J4tqPa0vdj0+Xdq9xtwpvfb94zzpe1W9lSitPKdqcb1Th548SpAsvCMQ0zsGh7298mndu/tm
Nz3x5fQ7UHEoOZvtXjtw/5q8tjSfPMadir3TZqq838qyPEVvK72qRh686Ul5PZr/CbwzmiM9hGCWPdZIVz2gF0c9917vPA6Der2S
FOg99MCMu2EkLLw8qzE9P/bJPGQbFr0JGpg9HdqQPajxprwEqGk9biycvIJj1L0O/aW9NkoIPadQsTxcrKK7NPIVPUMQE7xk1Bw8
Rl88vUxWAbyYdso8Vp6RvXLSGjvU6wu9l701PUWUjb2G0WQ9/EaAPV9fHj06e4I9RU6Gu856X717QeY956CBvCGcjz181j85nUz9
PaEyN71Loaa9ymGfvA4NG76Aixa95s38vfIut71mZpc50BGBPPte4rsz+6y8bNUkPhMPuD17L6K8r6QEPoUT7Tz8hjc97fKpvTPn
nTpeIB29WuBhPSba7ryafd88PEzEPVy0w7zoZhq9YlcHPZBEwj14ens8rAyLveswgzsrMMy8KMpGPGKODz0a6TY9YVGZvAY0Ib2F
fZa6s80IvVKuFb0Q2Xm87M4JPhxrCr3sERg9C8Hpu2tC6LxOCAa9yQO8vUoQGzwRDh89SggIvOndWrwvI+i85MYSPHJYTz0jxca8
6v0FPZaairwCzlg9PE2zvFX7pj1jXGW9gh0WvvL0gr3X3uW9fUXXvI4UqL0jfGO8/iESPpxHxbziW5c9ajASPW5z3D0oVAA9f25M
vHAwrL3lnRQ82nAZPnujab0NWrG8KAASPmzz3Lo6ChM8DYmNvPbbC74adJ49N6dhvTDvtTzgj527/D50vRvo9Ly0gTg9ohPEvBiL
/bywY2e911igvZTkMr0VYuS84yWZPan/1LvK6Lq8+eAavWQe67zMS7e9tc8/vJk2Lr2EVUc+a7V/vXfaYTwsPoI9VuinvRl3Cz07
zRE9iC4ZvXCEpD1M0Sg9tvNLPah9cz0Ghqm8Vm0vPo460jx2FQw9ukxiPFK+IL2/izk9ZON/PTkjqjtvhom9fSHyPKoDoTtgI149
tHGDvOJ3eDwSXKe8Ax5cPYx9kT3J+Aq9H2mBPatftD2wQxG+tWI7vkSHDb7WgXW9HkSyPHQZ4LxLCjw+c0WaPejD3T3GluK9bxYH
vQ4ZNTwJ9wS98b2svbwnoj2WoPC8i5YEPmB0ZT2ONou8cV6hPRATYzvU3iS8RkoIPUzwlr1bOBa96GySvfg1mTqy06w9oDfgPAjR
Pr0XXfc8pTx5varwA746F7m8abMZvkbDo70qwfW9rhmFPKIW6b0GGPE86cQCPne9k72wLaG7chMbPpw5nrvIMBY+fIKvvfLFuL2v
KjS8VLqLvXQczbyep9I9VmxdvXzQc73gwq69SeMDvpRV9ryaAwU9wMYKvlHNPzrxFh69Zx/6vWAcHT0HWmQ9ssgpPI1s1TwJyzA9
o0tkvHzaML3LLec7M6U4vd/gRz2GDZ6818x5vdDi7ThC/5G9udM/PaMb+DxlPxC9/ZSVPRxEETytW4S96voQvTHeEbq+OAg9SyTh
PQSJ5L3e9Qs8roorvUTYmD2o3g29/qEOPYG+qbyBpq+9Wa/bOo4kM7044Da9BMrJPC+aWD0+x1W9ng3jvMjAzrzPaRi9aTKWvKkG
wLw5Nu872sYJvca2fLleJYq94ryvvds5nb0fcPO8VvqdPOKqdL1dejS9j9FQPtgfMzyLHM29IHfZPbTYyrwvQTs9csF0PLomiT3O
TUO9qAwcPRfBLD2IBg497zVTvassZ72UP789SRGcvC9PVL0OA6m9OPeAvI93Xj3qdyG8ISmHO0ktI76J+gw9WPuQPDaXjb2FEuG8
B30WPVZ/Fzzg+6Y727DmPQblhT2yTvc9Cx7vPctuWTxEzHs9uIYBvC7aZr1+2L081nIGvsXRjL3bOCg9d0BLPRxLlD0r5ay9K67S
vW+NnL26jPu8yZ+3Pf2DGT2ITSS8olatvenKAL0IACq9X1SRvM5rjr2olwM92Nb1PGCceDybLBQ9YjT6PAyUubx4BqA92oC6vIpL
J7wQZHc8VwUTPAaIeT1Y6aA8MfpKPTLKtjw1Mlo9SPu5u8hnIL2kRNI8Sg6zO6CuLb1Muf27Es9dvWRp5b1saZS9QIiGvfqQjrzW
X9G9fpYSPe9H4L28v7Q7xmoeu5+nsT3PdbI79c9APWIUCT1dbzy8gGYXPcRwIb5/fCg9Dw15vand6b2RREC8JuH/PPFjlb0s0eo9
gNyJPQoj670Csj47p/oQPAvFlrtO84q90NqLPMyx2b0MciC9eRpsu90ioD3mZMq9zmSaPUrIpr13iva8RvGCvC/HiD3c+369JRvq
PNxXKDsaryw8tvsqPRYlDD3hW8i8XY9fvXUbQz32S4m8KKHgO0CI9Twm4tY8qHylPI2iYblkQZu9JIiBvXPDLL66OIG9FcLivcYR
2zwHdPw9pHygvSj5w7wWiQW9N2LUPb6o9zppSys8BIPePbGLbL0mlBY+nMovvQJGab4wijm+tfWNPGQkerziuAA9/J/6O4GOjr24
Fe88y6FGPB+fkL2UueW8JeZZPU+mh7yTeOu7YgaVPH4Aor31HNM8eZkKPTBtoz0v1Qi+vvxdPUjeXT16Mys9QgPFPGI6173K8+U7
VipqvQOawj12GR0+hFDovarS473Rnxs+4HlgveoeWz2l+qi8WdI2vYbnhb3/zOW8JAnzvCdq1b1YU4G9CAqevcxW6TywNhw+5yiv
PKcvKrst6ce8/fk+O+xmDD1f8La97V4CPu9tv73kG0G9BkGiPTJT1D0Agvs9qVirPeMehD374e08WHOsvNDL4LwVrVM8fUY7vWvP
hrqaMzW9vwqhvEjd4rxVaie9v5kuPrbSmL4ssgs9HwubPTQPvr0iQDY9J0shvoOAoDzSrbQ9/9xkvQWX3L2he0G9HgN1vXNHGT2g
71O9iFaqPCBAbbs0oJu9HoEQO5FKVj29p+k8hE+QvIpjWb0eDOK8alOsO62lXr12fV+921BhPdc2sb0ww4e9bNTuvQubyL1y8aS8
0KCPvdoRWD2c+Bm9BPCbPRKirL2VXRi+fG9HvVKQrb3mtx6+itblvDBHxr3HdNa8hliVPQ4Po7zjE768A6oWvFiHRj1y2cS9XzZO
PVDfgL2Qqya9J2oNvandWbvWwse835xBPR/EeD2jIr08hfrNvABwvjytQgO7S+bTvSlek72uNtE9subyvFrBkr1eciQ9EAUHPgat
jr0itn89WH9sPXk4iT2S4wY9by/FPdaEJr3VZfY7WYzrvFAb1b3lqXA67IKZvCr7HL4qw7O9uHqzPPKS7LyRnS29uqDsPT1aH73I
j5C9bT3bPYL7pL3p9Ea+hps1PULNT73dyu89wqZXvZxMHT31kOS9JlLOPCO1xLs2oFi9WDHKPctZe73vxp89d8imvSFAUL0hnWe9
HxStvDkXir0NCwG80GayuNbNkz3wVrs93ddFvT0vqT30pvq8BlmhvEp+Ab6zc389CJgXvm/YKrzfZMG81K8vPC2Njz3WEr08wo+V
vDi/PbxeD9Y8FfuVPE7KHrwVLRq8PAyzun/yqT3BVkY96XGku7MKPz2aEKK80xE+vSYOIL3IAuo7FHJpPbp+E72njXA8molaPRyA
yz3DVcY8grfcPQCXD77GD4C8+4OQPAxl9Doq9/k9BHS7O6wEGL325sO8RjkKvUbgdr3jqQu96+PKvL8CkDgeJrM83USWPNcljz0X
fC09khIOPeInBD1QvCE9TKNdvQvMt71NrVW9XmBFPSipAD72aLu9Ss1GvYJWIr0PGxA9TnzbPVsMCb7a0g++I9uOPcZT170cv9c9
SfjROqDmMr2eH8q9WN+rvXyRqz2vfQY9POECvefRRbw0dBw9Es0mvayXGz0Y7Rk9gzM+PVoInbwMX+i79+jsvKzrPj2Q6ca6Dea+
vflhBT7Qt4q9oAqCPbpU5jxChUE9J9IMPYBFXL3iUk89eJ8kPIHs1Dy65bC6j+j7PLabnjw8TNE8Mgw/voOCDz2+AcU9ylCKPlge
MD2YyY87Pz6/vbiS9jz1ry29z8sFPWyB6DtEVYA8lcvPu63Y7r2QTK69Z1jtPLGDDb5Tzj49GO2fPRi1zrvftIm8NBlwveV+zTzA
zqi8pkfqvRYXtD3+AmA9vpq7vXht5r1BDay85ROXvMYUBr5pAAo+AxPzO5tbST6FnMy98McNvUN7Fb1c0JC9FqM5PCLcoT2toWK9
xrIrPcSAtr2IhjE9EGRQvXaBlT0atbs8eWUUvZA0r7lHN9k7s66VvJoy4zso6MQ8a+2gvMUlj70HvHc9XIITPYp0P71opcM8sPuo
vdA5zj346uC8WDeqPBZnl724Ocg94Eq5vQUSlT1BWJC9v3mOvaUKnztpSn89lfWzvWT81r13d9y9aB29PM3PdjwIO+y9EKRBPNuC
Qb33OeU9TLRavWoe0r3wcMS5dyETvYf1ej2wQYw9JPHzvQRzYTkwLIs9TSS4PNbvx7wdJne8sHYUvYEoZTwa0hW9xLKIvCDWBr3v
aNs8SEznPU9v+z3L6Fg6Fq2AuppAkL1MuLC9wQyAPdokLz6HZSG+Weq+u4605bwwLkI9bQVJvRUeljuuUOg82D1evYK0sz1pkTq9
FSAVPbN8Pzu7sQs9Qe1kukvtkj2zimu8iBjrvHyrEb1W6xA9vovhvNDbPL1yWcC8Ryh3vC39+zz8B5u9VyR2vFSbqj0A4H40BaMT
PSzWFL2nqEi+vKQEva7wm73UFZc8NBILvrQ0kjzDSrM82nEEvjMN6TyImgq+igIavSIgJb1SmUu9bGUVPopdSb7+Y6E8AMFXvV9j
Zz08geQ7P9EBve/e7j3Ic2a9vxIZPrZRpL2PoJU9gEaEulpkE74lgYu9CCVNPEm2yz2zhZ08rcYRPuu4Bb4iloM98ocqvLHewr3c
5Lo8RI7KPNTRZL3iO9G82P6DPM8mkr1+JMW9Yk4bvcELnz15hce9pCZbvBNICLzKPa47pBCiPeXW6j1QJI+9IK1EPBTMfTx01WI9
PppEvuhipr2QhaG9+/vZPRJF87x9laI9mwouPQ49zrwnYye9kUVZPW9m6b0Jane9Nmi9PRhXa70ATmS9gY7+vP+nQTvybkE5tlOM
OioKcTx1OQy9FUk1PekIeb3MO7a81a89OovqHr0+uA89KLHuvBNTjb1FL3C+w3kkvV6CmTwHa2C9UxLwvPMoArwW7yq9nOUYvbKv
K72Y/2w7ptBLPESv1TwTWyi9MkeWPFZyEr2mpQy9xUiavCdPHr6ySQw9ENvXOxAFErzIIbS9CJc/PSqrojtGZjG9XYEoPfgoAL2r
NHU9AEQ9PaLrST1jnle9Qj8IvWJxo70pYOi8HA6cPF6nGj56paK9YNxuPJMuXb2bx4Y9/HEOPVbAlb0My3m6uGgQPEomCb2diA29
N6z9vJ0aTb0Ayz09voBdvdTRCL21kXQ9Y5+ZPUxe/D31OY89rVyDvRxlp70Y3DK9zFXAvHn4bD6IrAE+agUsPmyz0jve1X69MAae
PvbF7zwxxew89hITPcn95T0TqBg9qM30vWi2UjxNrRG+CcC6PUhLr738RuE9HOVVPXZmxz2iNO26EH1CveDkZT3k10o9kFCSPEJi
XL1i+A2+6MWEPNC6nz1TbLe5D5LjPQ/96L1sYiS9PEfFPTaBfj2H1L69EgurvYwvFr0XwwQ9dg4Gvrq0yDx7FCw+Kl93PqSfG77w
/rs8KUOCPMnObD3H/xK+LmWdPcqa2D3Cbx+8tt2BvX8lAL7u8qS9Av7OvW+eHL31QEg9QPCePV9dWj1jSFI876tUvvmTD7w7aZK9
s3PIPFbCRT77B4c9R0OWvfecCT7XoFA8oKYWu64Ygj2GIEU8LYinve35Ib7orwm9T3y8vQIwpb303xW9T8a6PT9Vr71RSEU9P+UT
Pp7IRr68Lj+92MYFvH4lrL3U9K65WNdIvXTZab7mjSc+1sRavSWQIjujBC88rG0yPBxanTzS04o7uPmrveOWBr60IZG891g3Pauq
crqHIxG8cI12PBkZI72FoB49hOeKPPfFCz1tjm88Zsm5vfRfjLz8jjG8KY6PvRWW1jyowiY9x04BPsN3xz2eLem96Jbwveswmryo
3gG+XXDRvMAvH70wRLG9rrqVvSxM2D32Nue8uJnxPHbIeT2HGYg94p4gvAY5Sr31/iy8HrjsvMWl6jwa7Ug9khTavAYq7TtA2vc4
/A3cOajJWz1zwYA8oQuwvB7Bij33SFm8KfAUPLJk3r37EIY+lrc8vcSBML2amzq+1jimPfNXw70qqXQ8y98LvUMWTzuGxTk8WnZW
Pat+ab3+N/c8wJLAvAwgVT0MdUw9kT+OveEJkb300Ze8PtkFPr85fj0GavO9KWUGvbxD3r2uYkM9KRExO8mPDr5wNJu9MpsyPnC5
Nb0uQru8v/rouzMJ3L361O+9gk+DPaj/Jb5Cc5Q83Dlwu3zCJj7VrBs8KwfzPbSoo71ucRW9wHc8Pvh1vLzsOEK8Jomuve2nrz1O
lEE9FrI0PfpGgLwflig9RzvaPVhHXr3zPgC+sz/1vOsQTLxsR/m8qCWePYvTc71ke7a8SgabvBBJzT1ajpi8LvHVPVuwqjw6wqw8
/WFUvTAuVrlCSmi9ZeFkPe+FMj0DeHk6JvYYu6Etdrym7Hk9iasmveNnGjyj7zk8ArYNPBCHGr3w4549QjrnvJ5oED7JxGU9xD/8
vAaV3T0tK2s9dMeuvZ5sLj1mfre9Q4ITPcsWEb1TQyy7Ddo7u3t387pghsI8GZQbPTrtkD2YDpC9vX4MO4yAC72+rJO9pDSdvYYJ
kb096mS9DrudPfrUnz1VOs09HBI5vTiv0D0WPGO95ml+Par+DT4G+LE6NV2zPGy+jDz89zW8eX2OPHBC7zwhHQU9HaUOPqB56j2k
tr69PVx/PHnNDb0Bmjg9ZVgPvU7OcLyJ+Cg8pB4pPHDRSzzW6yq9pG27vfXTN75jFWa+EKtXPRhizjxKG0G9Q7IBPoaZTz2XnKC8
jG1KPTpzqT38uT69RHE6vrui2b3ACZ+9I4OxvSyIor2rO/s9+iuFPYTn8rxIKeo9/AvivNN44D0CoP68TXvOvZEWZD3/3cG9MJNW
PI90s73OGPK8s3OVvfQHH7oFO5W8R9v6vWiwZT3ybT09hnB7PNrdtz1F14e9hwG6vRLgND2U5RO9jX1RPNLKsLuc4AS8e/KEPEP6
bryuxDK94mY4vVkw2D3E+hw9o14XvdXXR7xHQ1+95R7Xvd2Mkj0SR/87xKb8PCOx+L3Z27+85hPXvfORxboWdrk8zKz9vQsikb2r
qlG8ORADvgQ1hjzm0QY8Mq4hPdzgprzAuGy9UrievXhkRL153fu7mGOCvO1JCb7Tcoq9M1N7PbDgG766xNw9q91jvXBiwTwhEHU9
AOUsvtU+KD1uvFu9Ni8/vpZXBD48+Sc9zO/6u8OAM74sDHu+T0bxu908rr30Fg0+pBWjPHasXjwTlFE+4RzFve/KKj0IVGa904CM
vUsBqLyRbi89En5GvZUAWjzpPZI8bQREPDrm/LxzyKw8WqFmPchvi7wc9HC9X3KsvMmQHj3opZw8/Ym8vBycMr4mizW9OIdLPZuD
Gr7oSOe81rdmPUrcVT2TwqO9igVLvF8mqL3eSZI6xUaiPQYAdDy1NbO9WCL/vPJ0pT1frC2920uvPOyln7vZVuE8YJM9PbSxgzuz
xaa9AEQHvZ9387w1yVa8z0eAPaHvprzqt8o9STSGvBszqLwOKtA9biUZvS2Cer32qYc9gy0rvdA+bTw//Em9usRxvgUbvLyeQes8
mEFsPYYsNr3F1hU9as6svXDRpr2wipe+hLScvWbetb1ww5S94CfvvBIws71H3Rk9zEaXvW/ofr2Vs6y9yrxFvmi0ND2t2uY8KF35
vOQi1js+rMk9HwBevSVGcTyZJ629UE+0PWZdyruZHZq7NxkIPd1B/r1BCe+7CqsxPZpzlL217bO9LsVwvYmMCLwcKZY98OQyPG9t
oL1/0jE9rwaqvLS6uL0DGY07r1efvOpBeD1CAy49zRStPMBwE71QCH882lGgvRpNuD3YWZ+8ioT5vYPxmDw+GYe8XPHyPGK/gj76
bM+9thhPO1oGv7swCMQ9egvPPJnZN7xHvo88K6q1vBtjp7vuHci9tmQgPWtrQr3tSRM9+f02vdCjtjyNEei86hl5vQDFJTv+mGW7
iA1kvoDDzryuUJC9WBsFvdS+Er79wy6+DmxAPbpQNb5kIL+8piqIPVvyCTopPRA9ZcOFPRMYkD0fUvE8lPW8vHgMIT3J3JA9X8HK
vXwvq73ScoQ8SYcIvszGAr5WIIK+yIqivTjlRTyTBeS9l74SvUzt8j0M0Cy99qoKvqEsxjy884k8iihHPeXYirxihWK9MgzhPadg
bD1ocaK8Azq1vNZ8LDu8K1g8NGCyPMgFVD0W8ka96b8JvSJ/hT185JU8iSU8PUD6mLuFESK9dchpvDhcNT0ziHw9b9MtPMSTJD5J
WqU8tFhdPUUIrD0GWNm8baITPfBYPz7ZFBU99+8fPbG4iLwfSLq7KrY0vhCXKj6OKre92tXOvXIqlbwe2ws+e1xqvaJaMT3OZrk9
GqJIvQjEPL0Ldqy9mHI/vATKGb77DGq9NOFAPEjxgj0tKTM9wBMuPIBFiL1JLkQ9HhgdO62/n7oYriI9EvKOvYYnAz3dRQO9mP2s
PcNkFb5Ad7W9SJGqvfen3DwQEre8DrCNPeW0oj2/jc67/Y0iPB+8AT49jzI+XdgCvu+0dj63M9o8C/YcvWMEV7704pq7oJsVPbBy
07rHeBk82FYBvSoq7zvUT6A9pJSqvdWYJj5yFtC85dJZuu0hizzoDpe91PZsPEk1mD14KDw98EzJu/+ywz1ApnQ96WMXvLHM17yj
aAu7NSrVunJAcD3UEqa8F4yRvYEwETyzrkw9BA3bvdT19b1pjrO9OtAWvQT2vj1vrNC9vWTJvTUanb3IMqc9PvVXvrw5xDzG6OK9
88/svTI2kDzhhIs9SIaFvd6Gxj1A66K9E716PQeDnr1t7IC8z0LCPE3MHT4G+AE+RNE7PfAeY70QDfE8BDwpveK1WjwwoBK9ebKv
u5Dl/LzO9Bi8+AOqO+etHD5eJwa+OtVLvpyzszx49Qu+s1hLPZQfDz7d5Kk9HGgCvpr8uzzzIRU9ikdaPbJ0q72GfwO+y9qQvZFC
Aj2cvGG9u5qGPBaYx70sMqI9DwOOvSebKrwFHhk8kZdFPN84Pj2SAuC8a2Jrvf2Pf7xUaJu92XyJPTddLrsXRco6bCivvB2Gh72N
Sos9+GeHPW6/C74UBNi7C3VgvNyLcD4jMmi9s4z2vZDmmT1fgII9+KnkO8WOjz3S5Bq9f1vKPXZ6wr0QTFk9CEFbvUDBaL7tbm6+
1EkkPRyVuz3gSFO9jKu/Pdx0TT2MHRo9w+Aavcyiz72kscU9aL/ovRKekb2KIrk9SRmZvPzal738RAq+A6gJvoehWr0UIuq9Wp+h
vaetv72kA5S9ic8pvajHBj6v7UM9Uu07vbw+FrtaLU49yH2wPHQlTT2d7pS9r03xvVRChr7BFv+8J/WyvMoR6z0DShu9NCpcPUY9
9jyMmeA8Gow3vK/FAL5Wv6O9bSBsPTyGaD37t+C9196pPKi+zLggfpY9WEg+PbZTijyhnGS8qeCdvbJluz25c7i8XG3uO9rIAL1f
s9s85cCKOqYJTj3IjRO9o2nBOx9yML0UkSI8ZtSivY+DA73ltIa948pyvZ8hVb3HpZg9yG+EPaBDhD0gH5k9AR+GO5WFwLyb0fY6
+Laqvbo2CD1v+ym8ZFYyunW1Hj0YxjQ9/DAZPZL6hj2UBYq9iMoJvvvvqzxaD3a9nNwwPer9Q70mKU893N1tPJW+6T312E884xEo
PWt7ZL16M8k8hNgJvaxxXD0Qrk69CuvavSjEM7yGw3892uyRPdZ/eDzBX+y9waoBPZZnD72xmb+8q6QvveDd3DuM1OM8nblOPGS9
Bb2ud6M9sDcUPfaW/7y6bDC84oywPWi02jxqK4w89nmAPKbigrsssV69XH8EO289kb3m4bw8iFmLPeebYT0G9P69wPnDuyZoqz3Q
8OU8nyhePFhAHD2Jpgu+qRqwPQ40lj1nxlU9iq+dPMOBzrycIkc9arwEvsoAwDz+rk+8+mVkPQD+9b2nPLc8m5LIvfhq1btoWny8
Km6VPaI7gD3DWs+91pZ/PBpj2DxXV6c76YPcvKSdBz20Dus8RjqePYj5VL08Rc09qKecPPC2IT1myZM9EzLRvRR/Tb2QFJK+68Cg
vPYK1z0qbES9yqahPVBeMD3IBw8+cKtgvfjXuL3bkrg9Ol6UvRT3Lzzesou9XHdJPoPbrL0noLI6cU4mvfUI8bzCalG9W0/QvUtJ
Br5PKIU9yqqRu1o2bj0rox097U6vukH3TD1WxYI88Lb/O+iFsLpPDI69joy6PKUeuz2f6Hk9oNk3vRfS8TwI/Wi9kca8vZHLmr3g
BGi9TAdhPV3WvTwTHwg9/GF1vdCzzj33ppe9E85OPtAKnT2nZgw+jkEiPT6lUb2HVLu9TANePcv0uz00SlM8nByLPYdPmD1bFqI9
5OuFvFaRKD30woE8Gxy1up52jrxavj09wLMzPT0wVz0YxTS9emMZvqSScTwd2dM9ZT+SvWgFx7xgMUu94YQyvd42hj0YKGU9FUbr
Peshrr3MpHg9nn4APBlco7yGddU84UQBvsPeAr1Dcg+8gWOAvFGqfjy6BjO9tQgZPU4Xp73c9hC92xWWPHDcBD56iiw7M2trvKpt
rj3aIrq9kdcZvZ6dbb0wtnm9mGlPPYpPqb3USQe8PG1ovcHifLzk0RM9nN1SPXg2UT1d3Ie9tRa3PRWq/rxwIXM9OmhRPOylVD0R
S4E9ktKpvanUFr6TThu9RzHVvDAE0z3Ev0m9LHe7PdCogz1PHgU9xnY5PZE3YT0R4ae9r9iQvQueGroWx5u9+ct6PQaDOb6XSwk+
fBybveEkhz3+KyG+3+8HvE5jIL5IxdW99ZgiPki1I7ycVUo9uX47vaWCWr07Y3+7SF0avSMy3ztW2qm9Mwq2vbzViLyTGDq91CGg
PN/O7Tz8Wcu9KpFKve17pb0OxgI+VhIGvqryFj2Zbtc86MYGvU0MZz2Nco67GnGNvf0gI7sMje28krFaPdXVA75Veim9U5I+PTFA
xTvzDKw8Sr9EvSHzNr3BEfC9ot5ePUnlgb17djs9/IcBPc/ql7wMrv474vACPRTkgb0ZfHW7LOLrPEI+QL1mvQM++uMvvavymjne
X/G9dW4iPKgFaD1CRz+8y3+KvVFbSDxJFHW9XoG2O9QCBb0/Org8cmL/vMfA9Lyiy4G9XFWOvHa4LD1MtIC9DJssPRsVqz01/RI8
6mEHvTs+KDwIZU499DyUve6mfj12Djs97XTWvE5CH740gKI8uWUzvThrXj2Wz2E9y3qYPVyFpL30h729gm8uPEfsrT3a6g2+Sk0t
Pbrmhz0u3Yg8HVREPGsg2DylWFq8xJsPPa1ayDxpQg89iRxJvWBaVzvLIDS8PhmIPcXHvbxj3y48Qa7uvLXiOr4Guz4+IChuvV9e
6r2WnsE84gxNvQyXs71fQqE9C82BPTMznD0pbgK+qJ5FPjpY4b0M+w896oOjvXT63z0QaJQ94M5FvdQ2vzy+mls8x9nNPUZTubzv
pgY+V6GiPfxmKL2h/HE9ef2OvSs+vrtcRHo9YFWgPdB4Gz3Dcho9UMxzvqbDIj2WwCg9Hwo9vfUBOj2eWuC9iWCcvb15GTy8GwI+
h/CHPVcykb2UEBg+cyNUPf3XfzxZlb89RMlHvnTUuTykxIy8ZvbovQIdqrpRGHs94kacvdCgFT1abNa8vILjPCqIwzxVDfa9JdQI
Pc/NHb2EABq8QI8HvdH6Bj3ecpS8iIvVPbNWFjqxwsG9ilqVOxoCzT1ghii9uHfFvTDzuj1sPSQ9ye2APbY5dLxGdE+9Y6DTvJzk
iz0gtBG9pkKUPSH7kbxSCze9bfwfvbNNGD1ljLS9vkkLvW22Hj690Ae+OVoCPrHFe7xT/uy9KAi0vC73qD23i6k9C7HbOzQdZj7y
7ge9vR37PK0lJb5604m9zj8AvrH+ez0lTQG9MjVRvH22Vz3eiB+8BFK/vHLasbwAG1c9AdJlvNpNSLx3TP08V32fPOwBJz01pWI9
ONkuPVgrFL2AFoi9FL4TPa6azD0gREK9CKpYPdSaeT3OV989aiA7vahTtjyFdSm9LeT+vY9OSDyjuxW9A/p5vfT4ljyK4CQ9K+XZ
vMCDU7t90as8uJeJvBbLZb0qrbw8RHlLvdfHaj0+ADc8C7sKvEN07zyihss83aCfPQ4Ihr3IC9M9Vqs+PHKmfbqOMi6+EcIVvmhm
vzk7dSo8IOsmPVyI1L15utM9YZtjPWbnvz2cjaK9sgmsO8nZPr3Xzz+8KRs8PHBy97zMrGK77rnBvIrazL2wBrK49Y/IPdrv1r3a
ih09sXkpvpowRr6iZ1+8u03vPceNuD0UqXY8OgroPUhBxjr8cGA8B436vRIL6r15iYS8A1f1PdKPz73FQEw9FbwcPV+t7r0Qc2C9
JPVpPb+Vn73YBQu+6vyNvbv8SD1+0io9VzroPRTc7TxFe5+8fL0HPV7O7T2i2Wu9QSmUvZO+kb07bne9P2Q0PbqFlbuo3NU8vTTL
O7plpj3dDqS9FHvhuwXUZTy6EhE94cpivcRlJzwj6sG9wwSiPFO3Zz3Gn8u8bEXmvL2BX7wwJSi9j6iUvOXEV7wMNKa7zksSvcSL
bz2E1yM7ckdtPQiWCD5S7Ma8/fbzvVIh9LzcDUY9jlY8vaN2bT3f4sc9YUFSPdHcjjzxhIi8uQhAvM62Ub3TNSU9mxqyvLnudb3p
Z7e8CFWAPc2XiD2SXoi9kgkNPSooij3YoKG91jwXPjCt37zDHx28JoobPQo2Aj48SQS+oNXDvYOB6Lymqeo8tlhwO3gkgL1uyp29
uVIYvFxLvL1+62M9x2yivcgwoj0VnwQ8Tb/RvBFdVj1Z6Jg8+3M9PHqUmTz1MEO99Qi5OxsPJz0iMoo8u0dUPV2fjbzGafy8ljE5
Pj8i7j3dgzW+pECsPaNmyD3aaLe8kDmJPR5Cbb7IC3q9BnJCvapKirwU9YO8XgHovP/XDD2wFT29oSRMPD4sQr2EUxC9fvI4veqe
5r1fYMK9GkWjPfgYFL3aMgA+0QJdvornbTuhYi6+IPrgvEdYYbxW/J49PpozPPXnib3QUNo8dMY7vXA/rD17Q5K9xhxUvPQgoL08
7Ai+ZuBBvOn5LjzA5Nm9vM1MPZCL1zupSiK8yjYZPlZM7z2ccl69KhxgPWghwDyvJW+9ouuLPQqpxDsyhNE9eVZ1PFxfqD2OmfQ9
R1bTvdpenr3kVbC9b9w6PDwRo716HB68QJaDt+W9Er2mo/e9zxeqO94DnD28dYA8aKdMPpJTZz3yUgO+5zGGPWeS4bw2s2e9OLFS
ve5G0r2zWf09bqzVPBAjkD3eUaA8Fs7XvZrCYz2CCGW8vRGUvPYqub2cChK9vwkhvnstr721Vmg99OWEvvAjt72OEDy9liYqvhPI
3D2+PCa+ZQPbPaoStr36+y46zkIIvtpBFr20COe9ni3fPH6uUj1TgLG80WiFPfEpabtSq8I94PAxvVg2Az3YFTY9TPFLPZpA8juq
pKa8+b++u6XtJj18oTk922UqPV+yD7xJ07u9FC+5PcgWQb6Mf4+7DJfdvaT7xL1GPwy+1/mZPUu0lbyA6oQ90aXbPN8D1bwRhle9
LOAUvdsrQzxKRXS+kJQwPF/9ArwQvgE8uEU0vervgr3jGaU8PU7XvfZMQr0cuxS9zhhku9CPVzzbDUU9VEtzvboj/7zC3VA8y/52
vfJkC7y1GA49ZFLYPQrphD6oneW9NqwRO0vLH7zlORA93iA4vGiGoD0MlQO+ynZdPZQBab0reIg9mJQQvqqVQD04ySG+kYWJPMwC
Eb7oU+G7Iw2GPVaGJDyEg+Q9uk0gvoouCL12xX+7L8NPPe2uZL1G6Ea9yaJQPB/dqb18CSO9AAHRPTnBMj44WRI7pqqTvHY3mb0i
1vo8GeX/vXjU0rx/IQo+mI7API8GoL1frPa8kI8xvE5L6r1A5Ba63dJbvVHwyLxNnAU9PUbyPLwutbwu7Gs8zMmAvSyc1ryPiOm9
pVBhPQU9eTwaUTK++t2NOypIB776a4Y9Dt6ZPZMRo73OxZi9g0qiPdVJe72aJge8hNI7PXzxTDyMl0i8/yBfvf79Fr19PSM9PbHm
vARQorwi4VA8v61lu+cSPb16IXk8DQwLvTbyQz24Hdg77TTHvdKiR75wdw4+3INrPKxhOL7jBkO8CAoevu4cAbtyhA69AeHUvL4O
kD3I/Bi9G6+8u8gDRj23fOI8ExRFPd/K9zxDvlA9WYOrvUHmzj0RE3y9URIHvfYkCD3fBqw9TwAzPI/sGr1Emdy8GAexvGoVmD2U
XJu9dRJQPYtfCj53QsQ9yAe7vcO8CL7SMu48aNUAPVQXAj4CXwe+SThjPLmI8j3tGAi9gvsAOaVEkLxC4u+7YvkOu32XsDwNfXU8
G8aBPX4QULtQDso85acJPfhfYzzmpq+7fjbXPPo8PrxoSMu6/nzjvXguiDw5kEo8+LhvPcU2Zj2x5Ai9uvKFPcUNbLzhlIk9fxqL
PC6kdzxdy3a9zXH4vWOFM72QrZ09P6PUuwf+lj1NMKU9nns7PtYKDb31oRQ9STDfvLhqBj65JWa+TAdnO8Hn7j0WiYW9TtoIvmUp
LL2Ea4e7qANnvpXrdz0G90G+HjyxvBYGBb7GNo68JPtGPFHB1TsU/wE9DsmQPbsAIb4K1aG9o3bRPMehs7tV2pU9xHPyPeQZy7wx
JO09opgmPWkp1DxU/5I9Kjk2vRzx8L2yrNy97w/svU2fhD3AIiS9hREcvtl0FD1XE0A8GrKOPKykBTxvUJe9+XYBPt8Ug70B6ok+
MsrHPU7SpL1ydu66huPrPDwdSzxATwK9qgEEvjMxi73iAqa8Oy2SvWFhDT3cY5K8KFOaPYUmD7wf23W8JgGFve8cjj0nRym9KjQ0
vo7707rVTR09ULYGPrBeOj5IBTa9QY8zvVIUnT7Sx4e+rDsLu5p5lTuqmB49fY9cuwp0YrwlaNE8BmdnPRsTML3cJqU9PhrqvYrR
f729VF69oipXPd2H3TwqGmk9OtZGvfqteryp6sy7fFMGuwPgjrwttya9oAskPn4P372KWk49l/GXPEXKbz2G3bY9Ll7svMYtAL3C
mLK9jY+OvK735zwjVqY8gmTXvW1q1jwFmpM8XgKRvB5slju9uNS9qhX0vDJURrymQBG9lwCSu3VFIz1CjAM9pOu6PQjvdD3shQa9
XHoAPFn9S7242IE75FqsPOe6UDxbm9O7Km2DPDiqnL3zaom9JJspPm7Kp73vph68Jd2/vDK307sZm80949MfvYrIuT3ciCk+7AFO
vPzMyzwwGm09HOVsvfVyIL1cMDQ9ZAnUPFio/TwxqpI8ByWIvfzSOD3AWby9vDxiu8FkhL2kLaA9qOr3vZjDibssXPy9HbsFu74U
Cr7OFzS+CQ3YvRQ5sb2EmUm98h4SPDvlj71oFIg8Sc+4vcbh+D0PsnC941navRu5v73pnxA9v2jyvCuoCj7a1qQ75i9PvYJeJT1B
7qa9H+crvshJor1pS588dieoPQ2fFr5swW48fBciPWQjAb3Fr7y9RoyzvQR1WD0qONe8Pu+1PYbF2r3AGMc94E7vvaxzxL2BRRQ9
6kUOOwA2Ub0Bbo89th61PGIrgLx8mcW7ytJFPZekOL1QOBK9am4GvaQKsbwUuyE9KpSDvTom0DwMGWk74usEvv7Kzb1z8yq+Ntfr
vM2nELzecVO99GMuvrqY0DuXpLk7JHAMPawblTvi+zK9pBgIvU9uC73Ekp69KSfAu2jk4jwQtGi9YwBwvJoWp73srKM9pp+dvECU
F71/iMo8qLNrvGr/9b2MSTC+q0sWPWsblj0jKhw+Ufs0PEaWfT2eMn29JwV0PS45cDwkmKa9WdhlvBJZm7y1hI07nmsgPYY7bb1X
aa08/Pt/vT00Fr0RS7W8RuEyPNCzIDv1doi9i7L0vFWRhjrFJmQ8JK5pvfhuDT2KKvq7uvsyPqCuuTwF2607pJ3GvNO6Hj5Cjjg8
1pqUPQD9FjuoLRG+T5++PXZrvT3Lwg49iF8oPh7eoTzDLmK8e1uCPcgErD2StVy9+ugpPHIovD2trPS9+YtjPeOdur05dY89oNKv
PeiW870jAdW9IJ8gObx8D7uwnUq8VDvgPI9trTzG4Hg9dx/nvMeSQr1Ros289IJeOcLv8TxfrdM8tJTovOEDmL0VEJS90iTevOen
3b1cVqc8r4kCvl+ZBj0NMgO+C+mhPXe86rt2FR6+j3aju4QCFT7LlmA84q/Tvdl/rD2+r7U92t4APUz9wrxyBq09WhOaOsRaibtQ
kRQ+ezvzPY8CLbzEzxY+zD6DPfgonj1zoiO9BWN9vDEZ2r1btyu7ocuguUzU6jzVm9I97jlAvR3XCj39mBw8ZKa9PE6UrL3q87E8
L6L4vPbmzL2yyb26CG8zvUQaHz4e+jc+G4LFPVqFBT7+vkY999I7vjeNV70OywA+FKuJPRrorj1y57Y9tuS+PTWMrrzj11098FKU
vdpNXbzo2qi801FAvZ4Asb2nNhS8vUf7vOULSr0G7Bm9FMI3PTSyHzwMp+e85hepO29sa7xp7Qc9NgOIu5AwW7uJxDC82ugJvayH
470Fck68Sx2mO1wIi71sdfc8LgitPVxvnz2qsTC8eLAcPuwgHT17X386KQeRvKpyNr1lHNg8hF+4O+sWP7tASMw9BwikvWgqEbuQ
WYM86f2AvW42V7v2urU9vpwuPZH6PL1oI8M9vM4ivbAjhj3kdjw8bXmdvdpxLb0e//W8WEQTPbpvuj1SRQe9fFS6PTaZFbzw4MA9
BZQ3PTh99b3RXQc+nVRivFfnirxvzxw9cBAQPSPsvT15xrC8zxeLuwTAizu4m469E7MXvZgCD77I3VO9i3xlPElGxb3wtV+94LFv
PYkf+z3WhSc9z1YpvhCtsD0FFGA9PjR+PEsMGj4v/cq9xnCzvXA5Eb0Goy49Y2sAvqhB2b0eXoe+mVbJPWKcrj0gRvS8KxTwPKBD
er348Bu9AvihPQJ+0Dw2XiK9dVAfveviojwj54g9QHPBvbGE/71poIi8eaD7vBQfh7kRIIU9PvxjvdLXw71/x848tHtRPf8KlLzU
hvC7j9ZRPOoFiL3fyaG9ghVFPUWjXDxjppq9eKoIPStHg71CVua85xiEPdJFZT3/TT29+5E3vVaOj7sath09YcAcvcP6ebweshW9
dpUmPXdEdTs4UYS8iT8EPbZF8z2MKhO+EndPPAENwbyelEc9phM9vYIE9DxWTkM9LsEBPfyNDTxqeV+9kuWwPE1Zfb28b2Q9a55O
vaKy+LtmrTW8CKDRPVZH6z3Zk5i8XFWgPXQK0LoaAGk9wUK7Pd5O5DyXsME89HOcPVz7rj3gZWq8ykEHvY5Ejr1QVug8pJmPvXy1
Er1y5B6+oSKJvfilkb0vT6s9PO0APRQId72lYx+9lGyYPU5Lorw7UYC8qf0VPKePc7yg1xE9/EZVvUqYSzzFB4+97fpUPWZ4AT3s
5zs8HJ4fPtiQBL0zjNg9Fz/jPXprGD2YMY49ajxCPd1y5z1Iu5s9IPWWPYs4kz3RO9w9uvIEvs+l5Lu9Fds9z13UvXY4Rrx2OYA8
oJj6veF94zyWXak9jzTQvLVZgj2hI369uxj5vTHesT2gMkU9mH3Hu231pj3XRrU830LUvFAYQr2aX888xVegvcIQOL2H1oW8gdWh
vGJZbD0xp3U80v3Ku4KpaLueoYQ9ZMsVPZ+xoLwhCbA94oLKu8cSlztCINU9cGfSPSHYWL1Nlb+9tHnqPSg9kL2Zjya9GKepvP51
vz3osR4+yNWqPFFU5r2XEVs9NKqUvAIVjTwum/I6KoxjPqV1EL2B7NS8gkacPK32or1wfqs911mQPf/Dp717HY49KTzkPIndCT2W
ZFM9FmWcPD7N5jzMSl48oJ/7vbz8MrzIg1i954CoPN0VfzxMvNs8guwBPVXgp73GapE97NbcvJ31JzwiQbe8Mm1EvUnF/z2bTak6
OeUVPO4GuL0JX3W8w3kkPSqyP72k0Jw87KevPY7NIz3gXaW9RtSuPcf4dL1WjuQ7wgSlvXeSSb1uXAm9n4r6PJmXEr38vnA9p6gh
O6D4QTyRE3G9UN0FPeMlMz1QXSK9SgnPvdRMYb18hZO8LyHzOqmtMT3mlo09c9lVPRzoQ75kIzs97CrBPe/lQL3Ve5e7RZ+bPdvm
q71QBIG6Ev7XvZKmYb0gFI+8vyP6vLfjCzuktHK97Rq/uyApbr1EJsY8mJQqPJc/Bj49fWa8EzhIvU06wzudjXs9si6FPZNZhb2e
ips8e1aIPWPZDr22aKQ9+lNgvXqbK75MB8Q90C6iPcDOGDzmSx+832eAvOx1iz1aHZg9lkQ0PTF/QLwVUlC7khJKvCQ9/D1luC+9
GIsYvO7LoboSo5S9nOndvTOlu7tuAx89PHS/PQaZCj3kGXO82CN/PeAwpT2ekbM95nVEPVzi6jzdMae9l6covSvDZL1Oi7y96q8p
vOTVSr31Njg9GwXxPbre7L1OFRS8YexXvazaHD2UsCI9cjkyPb80vzvbTYQ9PleDvcrskrzmhJi8u4o1PaCwrT1iZNS6FgGfPBJj
3byos0k94nIIvFycJ71q0hc9jqNtPeglYT3vQLm9ee5GvQlFUb2iAlS9YPeKvf5vL7yD7Ms8ddmNvZQVCD3OArQ8BZG6vWgjOj0Q
aMY8ljhjvW7mFb0HTVe8gNdsvW9LRD3OUB08qpYiujEwIT1puTa8ho7WPTiI1Dwekbo7P1qzPO+5Cr190yK8yjT+vAoqvjy+kKS9
Lr6KvCgVaLwhpUk8Kbt6vQ5XuLqrVjA9ftlOvNE6nL1Qprk8K9IOvZBMhD2n9Sm9nqjgvTpPx720R7K97nPmvKBkHD2Qjmm9wUan
OizN0rxkEvO86hAuu9VFHL2SpTY9TkGZPRQArL3z/e29+MedPbfhiz2ZS+A7K6E/PfGaKz26C7i8kqhKPbn2tr1TLAk+k5MNu1mn
Ub26AdG8rJUEPS/vnTreZtc8Qe0MvdcenbxI6Ra8aEPEPfTmI736cZK8v4HUu91yKzumZky9bvL0PQVjBT0Uoto9jkQBvrQF773Q
Hrs8Ju+HPQ3IdDtOmMm940kyvipIGj046ac8Fedcu1TY3z2404e9zFKrPNmWH73mFxq9uDCPvQ3jgrtB/BI+5d7avd5KmrxcZic9
ZKSou15bIT1yTjA9A3cdvY7/QD4D1YI9jaaSvK6PWL3+knc9gvEFvabPNj3GI9c9CiowPRbFv7tvWZw8cNyLPZcocb3c44a9c2mz
vbO1zj2SCuo9pEwvPmTbeT131Zm9qdhGvLZ8sb3ouHs9C/3SPEqborvhHRG926Hpveq/+jxq/eK9dNEPvc6VNb7qFSi8kqtYvc+u
ojrEs987XC83vJWiaz2hdYW8304uPWpTm7xFtyk8rNiZvdVzrb0skmC8f1DOvC6wrb33b9e9nnZqPLwYlT1Wis086Ms9vm6aTD2U
wRW9OmOQvSxV/r3afeW7wKutPfNKITzTQqK9SH2MOuRQbruUJq29Ji3uupZqgb1XIXA8gjwyvZw4N72ATTq9JpojvtUJfz2uehK9
xZppPRm1hDzUiIg9sLgQvDh7Rj1eyxc7zcZlvUaOAjweCtE6qAs0vRiHV71eB4A7iJ+hPX8B7jzD90W+QrsqPH54mT0iecQ85yuj
PF2PBTxCKWk8P7O4vdsH1zxmF7S9iXeJvC9K8DxMrCe9Lx4fvSm3Aj7UnQo9N0j5umV4nL3M6Ba9zDX4PD3ls7s/1FK8yvaYvWaO
ib00Yrw8zKHivPFEMj07kOW7BdM+vdox3rxJZ0w92RSFParzXzwcVlE9u6s5ve+/N76bgEG93qG3vDT4ur1aJIY9jQSjvQSMlD2o
zg29QXs+PSUMzbxVUuq9OpxePJVS3L1OlSi9M0h6PVr/qb1/1OU6umFCPQpQXr1JdJA9d1aBvBWKIjuBBO49tS/DPehDHjwJXlU9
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
"""),
    'res2.1.b': ((32,), """
NXk1PThc2rs0Dd48+sgRO26kbb0VMVY7XcFuuzQ6VTskdn69RJOIvJaQcL1dOrK8ud6jPAAXwDtyMuK8eyirvBtjuToZ1rk8itn6
vE1VS73kTIO8yCduPC6BCL2UIQO9aj6bvD9L3DwGW1O9OvilvRh4iLzC+te8PMBCvH2Jobs=
"""),
    'res3.0.w': ((32, 32, 3, 3), """
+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
EafTPL4uw71FSgy9eoKZPTkiL77WCQW+67QQPgAkCD7y9269EhEoO9NkGT168Bi+OG5XPfmVuL2WoOU9SsEmPeif370osxq+UDVm
PfR9RD62T/S9YimLPXBnnT1FPvY7pODbvbZelL2hpaS9bTwtvU5qKr6HlqO8V3JpvWXCM7032aM94UU8vhBxB73gMPM6PCdCPjSw
2T24ZCI8N0PDPEIcVr5a4au9Yi7uvOcvO7424N08RFNoPVZhub39RE69/NuwPX3Zkz2dKDq9en7vPcJ+7zzek6m+RzUnPX+bhDtQ
ER2+jYqOPsjVmb1jtI68JL7IPXY4571Y9RU+QaaVPZi1Iz1W3PA8TsAMPAo3IL7EYiG++F1avdqh2z01ehW+nQlDPfxFjbzUcp09
XlIhve1SLL0jYpu7+GPSvIAjbr0wdBE9slAwvfEkM74c8yW9KEYxvXgtib3IIZU9YiGRPOseIL7MjzK+enuKPLLK0DzMbti8Yl5u
vbIMBT3N5qa9ZX1/PRz3iTzTW8E88cbCPHb7HT0W1yM93qINOyXeWT1q9xI+vETSPCrKAbwmYbQ8OJ0PPbKOjL0jEd29QrWVvav2
i71ipHc9HiQcvYDmEb1F+Aw9CW0JPbs8QD2KEr08kClsvdB8ozytRMm8V0zTvPAjZjzx3WA9taIevOL75LvwEwO+bQAGPSxR1L3e
WUc9jmw+vUOas7133Zg9MBkFPjQW97ww7NI9MqpxvGNcib2G9vE8XIJDvZ341T2Y9QQ+wl1WPSQ5vr3uU+Q9OzCvPbxyer15aOC6
fHrEPMP2CbxiIc49OJMLvaJmdL3yh069McU1PehkO75axOc8wQc4PRasGb0DN5K9WeNSPMAaEz6lY0C9VqykvSx+pr1R+Im9q/T/
PRcNDr4Mows9fK+ivV6fMr6aDM28IC2XPcDt4bwtqyw9U2IfOueoFL7O2wU+SofCvUiWP72CPHS8uXo3vVJ9vb0mlnM9SLz3POpC
DjwIwR09oEfsPJjnKz3u+lY8xBF3PTD4nr2Ru0I9Ou9hPR5y8ryeVrM9ogMRvbwH8T1k0V69FQO8vaq5YT3y7Eo99lPhvbpQm7wH
pDQ9g+31vCJXuL2kZ/a9UHjyvXomxb1VXWe9RkYovu5okr1DXUo9I76IvWqXmjuYGzy9mEwYvaDdBb2XbEy9g7Q7POwfG74TPy09
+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
"""),
    'res3.0.b': ((32,), """
Y3hLPQILgb3xKr29hGsWPSSlND3GXZ69Ty51PcskNb0xBxq98cmoPAR6ED2g+7w8AJVwPcundDwIoh49fvMgPRc3B70nR249xOTb
PPDUpb1aclW9PnMKvcWNnj3SAH89ul2CvQrifb3K57Y84ws9vfmTV71MC189ko9MPUIL4Tw=
"""),
    'res3.1.w': ((32, 32, 3, 3), """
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
3tJfvTbNA71dOQu+UF6jPUwXbz2yhua9IMbhPaGZar2DJ+U8ssp2vW7aiLztUKM9zhVeuzjoor3LK5k9H3CNPfq/q737MZE94wMI
u/Rfj70zSKc7UraIPeVd8TuMexE+qPkkPd75rr1UWbw7IYrVOwnStbtlCkk9lg3wvPYlNzuv2nA9GzqzvKsNajzBuHE9P31PPGs8
2r3H/wM7tYKOvaJYpD25kw+91piMvTBC0jp2KXk9ULDvOJp0lrypqtQ9u94iPQ9qC74GrtI50FKRPLLjlTvTQay92lhMPRBZK73M
hEW9+DNGvaPdzr3Q7Li9CfYxPNTuF71Q9Ym8tj5bvQlBnb3rtok95x+UvU8dmr0hZNm8rLk4PJa2Db2dwac71RI2PVzwW73qeqi8
BeFAO0ct0TxUbCq+pwqCPZQVjj0b7Fg9dZ6KPe/3tj2gSjw9/920vbQ1j7zMJvc9lcQuvXaclruoAxa92st3PagFiLwWsgQ9jKab
ve3kEb5G7oa99bKZvGLpXr1lF8w9qguoPSLkfb3GF4a97mkzO2ckaLwiY4k7gpSPvMT0Hr5vJ1W9uY8zvT1kor2nm/69g3UpPT14
qT1s3Ey9n+XeO2xcC77GBg6973TqPCQ0vz0xDvo9v25fPU5b6jwtXzs+VH7FPR46Jb35RCm+juITPMKjDT2WGiE9uYqmPSKox7o/
Zgq9SNriu62RtzqyDGg9ALWgPTYYNb2TuW29JjCZveXtrT1md3c9hClrveys3b1XX2O97t9RvWhHTj3xmnm+4nJwPWfdsz2K9qo9
PpajPYCq5TtR2PQ9y/invGA3Rz1Qvry7dWC0vGm6ZrxvKdg9SkvHPOtJkzzbKUg8jeP7vMoedzzDZa48Qw7KvKCR3rw8Eom8faN1
PSd2Br3I3ho8jPmnPKciATwbKRg9ElhZPYzknT23UWC9LTqZvNRBjT0RXTE9xW//vdzYGL7LQC276C6VvX1rLj0jjcu8elfGvVSH
D75i4pa9zCbTPSDh/b0OdUo7lhmYvP8lTz1YmFy9V5u3u4jHwTqnIdA8yUeduwFpVT19PJA9nP+OPaCEjjxZiSk9VQHbvLaxLj3c
5mI6REMPvQTMRz22gsa9nehVvkESBLzq5AS9W2aXPA/8x72yv8W7Z59pvVJzrLuYarw8PF+qvUMGGz3oYmg8uGKAPdo6wzyAorw9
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
YxtMPQ1qgT1O9Xu9Q/q8PagXpb0GOy+9FG/ZvQ5TXz1ifye+Rqy3uxLZ4b17E7C9LUt+vpgBJb546wg+DTVaPeZbIT4eaSe+2vTs
vF18VjyW6eI8k1G/vY5pjb0zpp29uMHDuS2fKjxui8c6ZlRjvT1jCj6Z++g8uFZLPWXjgrza2s89cWqIPaJX+z0W8g2+uERbvpcm
pT3SdUq+jOIRPvBJob1grW48yPjfPQbiAj6G/1s8Crf+vX601L0QKCW+CSX+vdvViD3wkie+KEbcvP5+Rb3pgQ29ZPZqvaY1Ur2g
1wg9T7AHPtvg8r32Ecq9C6lfvbq9hb0Wjkm+frgSvfbT9buxClG+HGVou79hiLxYtRS+dkvmu66hirtAu6K9VdLHvNOW2Dymcy49
AWoLvC3Tlb2HyHW7I3IZvYV1A70guq+818QnPRQefb03P6w9I/kYPeKYpD1QVKi9TbPCPH5Ylr0q7+S9FHYUPd4fG732WZC9IOI1
vRPm0D14KL88AE6jvP7xFj2YUjO+YkiavEK6aDzVIWg9UVemvBG/6Dzm7Aa9NU8jvW83aby0ymU9tMIfPDjSezvhRe68oYelvOgt
rLzHTfS8y2bpPKbVDDsoTTE8nGaFvVxthz13J9s9i4gXvOxpCj0a0j29AcYWvatAeLz2+Lq9eLUrPDT/Cj6ENCa9q9DovS8N473b
fpi9MgeQPau+bT0YqSW+aN81vdDVS71aJ049xlb9PDsxOb69v/y9dYu7vRM2pr3XvoE91DIEvbFwvDxBkUM9RDJgvWFYjb1/z387
ar14PeVcuzxLLyO8q6DgvYtoKr6i9oI9NJ0IPtXuAb5AC9W90G1kPkpC6b24CA29KE7EvEyYpj1APJI9yeqqvPySsz0ds9a9CqUX
vdzHerts+5a9xCINPYsutLqSii2+7lamve1NiL24WqS8VPIfvWHG/T3RiPU9G5rqvXMF9r3/dwe+ovkpvV8RBL6gMjW+WbXFPcZG
GD6g64q98mJWvVTTZD129ow9nrhhPdSQljyyO3a9rRmfPWwh7z0Wlea9eavMvU1WaT2CowW+64zfvT0ijTyl0ZK9ZNqTPbkxIz0h
4Li9eW7+Pcf7Nj6XfIe8+Jy1PJqlFb5GcIO9ECM+Pe62Az4543m9
"""),
    'res3.1.b': ((32,), """
BcppvSj1RDw+EiY9DChbPXRoBbyd0cu74fIvPb6QQL0cqZW8haB7PPafFT3gjh89Sm83Pbx2IL3HZC49g6hGOz5jwTxFzNY84+hg
vfRRVr3IysS8FIBpOy8DYrtIMYS9rDETvC+zGj2u8aw7dYozvXQ3ibzWuxe9RFKSvfGNBr0=
"""),
    'res4.0.w': ((32, 32, 3, 3), """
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
0OdjvffObL0FI549sDAdvh1aSzo4f+m8/LYgPY5fm7y1MAG9cXL1O0QCDj7347o9SpWQPZTJB71cc0U9DKOhPb1hfL19zfg8PUNp
vLZ4X73rxRw82ET2ulTSKj1Oic28gcOEPSTqkz06Obi9KIx0PIV02bzM5Wg9R2fKPUfN07qWJ369j6w8Pf/XmT1M79u9IkRdPfnP
Qr0vP4Y9DlNkvdS37D0285a9a4hnPRgZLT2HVk69pkZQvLcDoTzEGDI9eN+sPQjHe7xAUlM98Vg6O1Kon73QkgS9n6UCPvFY1r3h
ThW+0UlVvnCRBr4Eiz29RiUGPkLyNT0nUto96TOPPS1alTqPRcQ9zAEFPvpVzLpiB4o99Mz4PIDTA74Bg+28sh4dPUMMxrsBxwG8
PnySPt+zyj0zGd+80ZNJvVq1p70ScBa8rZNxvQqK6ry3BAK+Xu5YvfMmKD1DtQM98zZnvdFy1jv/2yc9KQw7PODw2Lx3uSO9eBnE
u4reoL2BZei6UGUBvYho/7sq6Ao92n4CPU41DL0Ueu69+Q8ePTVOrL1Yqdo9u6oLPZ2mtbwAYYe9AuuHvWklET69YoA9StPaPMBM
8L2k2KC9vtgfvkpVEb330ki+GN7yPKY2JT4rcfC8bq4qvtQXAz5c9js+1oCyvGoeRb4zFQK8wBCRuxj4hT0IZsc99OWpvbMm5D1D
2D09DNZbvep/K70ObUi80ATkvRivlr3J9E+8/v4vvbDQHr4bHhi9RWTvPM1jODzEcsW840yJPY9G2L1XlD08ZYVQPcdoCrwzxEs8
1PBavKx7I7x+Lh0868zAvMAJJr3W/Sq+nm0cvBd1ZT1qOgw+NQmTPUsVADsqO6O97efQO4gIyD3M5Ls9H3YoPdKfsL3/wig8EEYc
O8KnnD35RyK9FnOSvcVWXL21/KO9CTnKPKRyDzyW0bO8adPCvahIET6Y/QY+QoatvMrMCj1Rt7U95nFPPGCyq73L9pM9vtSSvTqV
Wj3rsAm81bl9OhmZET2Tdlo98hClve0WvL1aXhG8NCKKPfFmjj3Mbnq9+bRMPbzYoL3TEBa9sXCgvZKtpr05hA+9+LCZPMvgjL11
BAA8Xt4evTD0nD2uphK9Okx1vbO7/rwEbOi8Jw9BvUg/uz2NSyg9BNuiu/1cEL6xS3W8wluWvZTuYbyNCss7woeOvayJf73hrSa9
7eDkvIRseD2p/Zq8pTnNvd8DdL2+Jla9vRX/vRpxiL2ELRm9CEU3vfFde73/vtU84S4SvdhrvbxR0zY+jgtrvH8g/Ty4PZG92YfA
u//7iD31ro69kDmKvVtSWjzboYI99eSSvW1zsz2Ihg07cBi/vfNG2bwVLtQ9rKQOPnkK6rx8ke46jQCuvZPZMj0W8AS9a6NQPQiF
Kr12v6W8F1NVvBnbHr7vWic+/UiOPOCWMbxGLQk8DqhRPemlZjzHyFM9i25Xvc5XXj39ofC9rHFgPfummDzwBFO5UMYfviRnKj1n
XwK9mMshPgJo1Tz4oJk9npIBPVobAb49tx4+Z+8LPF65hj0FAt29VUWlvBy2GD7ZkK06TDRYPJYgs72TME09nsstvqKbDb2kl1M9
xYebvTUc170l0vk8MGhXvUoiXr2Ihmi8h23oPH8rsT3x6xK9iKqpver0jD2Ge/09asVrPQKXNz3kT/68PFKpve5/mj0jFZW9xG4Q
PTfR4zxPNoE8zek/PkiWuD19wZy8tGAaPXe1+r22JAq9Yy3HvZblwT3VpcA92WSOvYa3vL2+xju9deHovYupBr6f6IO9gEBNPQt8
mTsELwK8rLbbvaCq3jxsrzY80XK8vE4r7727yue9RLftvUfMQj4t3Y48XDjaPfJgN75XF1y9e6NaPUlVH77SqFw+rnMPvmO5rT24
ABM9dit7vXamw7whx0c9QBeSPU6YeT3n/mc9LWg9vgf7jz0SZ7G8fV0UvqvDDL1oS069gs5zPbv7ub2Lwnk9i0xGvQZoST0vtVS9
+ObEvU53Sj2Kgwg+wMszPERlLb4ROkW+6QGbvXWPmL1kPou8vBN3vaW2hr3aEBS+vVlavfH8lD1p8QE+y12iPagrjT1FoxK9W/sI
PaBkijwC1Ni7iHSevCFnjT0t4lm9GDJHPXWBOL0GdYO8D8rHPQVZijuZK+W8yTv7vbjhMT45RKk9wbYSPkb44bw1qAg+WOK6velN
eT1kOjo9oHe4vU431r1S8Km9MRIcvVkL6718dG29LpCLPbvu0j0wG4A8UHW/PZjqvL1bUj08/oQ+PRRFGL6CkeW9PF9FvTacYL0h
paI8DB61vQXbmzw68qe9qh+pPBDSkb1Ku569wJKZPZFRXzuGQZM9CtBlO8Nop7zqaoO9s/AtPRIGiL1HSpe9nF4fPvQ4zL06fLc8
CGsUvtYwYL1thui9G2FcvcL1Nr6vYJW8mOuUPOaqKL147+W8TSzkPJT95j3VjOm9M1TBvaUrFrs2KT89TDefvC6hsLs70Qa9/AhX
vQahqz3jnjK9Px/6PBKB8r0qwRG+BlXOvWkm/b1tVh49s9b0vQN3RbxIMYW86YI9vfp5+r2LNTa9tERtvYNbD70UeEK9rJ06vjnO
Sr4JGV+9QmkmvuA+Fb7Rj5K8CT/7u3nt0TturUm9zIF/PRA3D72HEN67FYL7vaD5Oj0esIu9rqubPYZynbyY0nU9pI3FvF6KkTrs
qsk9/SYHO9ZdqTsMsEI9y/6pPWZvMr0TyO29w2zcPRUHmju9IsS9pfh8PBvhbbys5tc9Mr8LvVRpwjxjJfE8nBHpvVaAEr06KYG8
jBaQPT+jrL1+MA09ZVN1PBqD/TynI2S9M5hQPeKtgr3H7Eg8+4nRPXLwOb28C3k99kqsPqDCTD4MoZC9vgiOvFDaEz12/F498p2+
ObzUlb204Z49IXoCvofTojxH9rE9QmHWPVPBpryDiFk8brKJPX2eTz0YvwA7mvuGvCAMhL3KSD28OfCbPbMVTT1Fs1W91lRsPYCA
VT0EtY49T68QvBvhur2ba7Q9BjazPeQjNDyCESq8fAqdvb3U+jxBWIG9WmQ1vn+SD72YvOq8Fu2VvUb4xr0PcQA+1IxOPcPYirzK
wNI9u6KSvGCZET7KXTC+8BcrPtj0RD1cy8q8yUmfvcouI70njtm9BrpYveSYmrrLOkE9/04xvlVdCz0NFXM9epvAvVtLlj3mxtk9
T4CuPLidjL1le2O93rFTPdZEjj4MSKa8duK0PQvbqbs+Kpw+/gcbvU+6/z2WjRk+X4RKvTJXpD1VYoc9o7z6PDSE3TxjRqC9iLMZ
vF2DIz5Y2/i91I6AvVRx8jvfoKG9Ur9mO/XG9Lyir6M90ObBuy3caz2G9OI9kN0RPpwp7D0CZXS9UvCKvrtokz3YD0a81EI5PXjb
gT2DRxA+HlVRvqgzML1EcU69DXWBPgIjpLoEyuw8inGJvWBWTrzicJK9GBzIOxzUjT1CQ4s9UajePD45wrkyqt49vthBvR6Hmr0H
ZmE9GEqmvX+4XDzjl0K95i9FPfg3jDuGOwI8sB0evUP9nry6vc+8gEUiPBhxkb1WRre8pCcTPQtZkTt9FYK9J4C8vOgbMrsCyQE9
FlcwPIyu5TwOSla9OGpDPfbg5zy1XQs9eaeNvYIeXjwjD4W9I6mUPEr5lb1IQn294vWIuihapL2mw2e8xZNIvNgK2jzTul+8Z6wL
PZT4X70yQcI8rr01PVLxTzpgvtE7FH/3vC3BmbzoPfa79SqlPJP/nr0xFZQ85PSzPIAlKDs9AZC8hLZovafUXTs/HHk8COglPQFd
gL0YYte8YlKgvdMXwLw9joO9Gs3rPM7M+TxwCW69fwGYPO5IGr0uxxs8FNMhvN/ZQj1zwRy9oyAIvel0CDss+Ae9F58VvGOdibz+
Cos8sG/hPKlMRj2EzFQ91BIRPQknUL3cipa8QseTvYArkL0oMfu8w7VLvUmjC731C9E7P2ICvd+eWb2XgDE7ZnZwvIDEmjxSOdW7
ilf+vE6jaL2FVZk848n5PNTCkLyyBna8ypxLPAXMzLtQ34Y8wReQveyG8Dxcm7A8xvkoPJsLF737FAI9Ot5jPPb2XrwsLA+89NSa
vXY7nL3zB3065ogzvBnnU716iC+9smyAPMmaWjtOXq28pJAKvUHwMDzBwz+9/AbXvPiM4Tkb1EK9doqXvZEcYb1+YpC9anU7vSgd
Z72dxEk8GZAcPCIUAbym+ju9deYDvKJUJTz14gA9soCivakxpjwQFcK8HiHKPMpmeLz2Gpu8bb8SvVg1eL2Oi2C9sWxQPFQdQb0U
O2+9IzGlvUrOl73FPlM8L2TTO91GQL2AbII87yWHvWedlL3E03+8IgYzPdpe67yubbU8a5GNPOrvp7xLfU289ZDAPPSsar2j2Uw8
BS7IvMAM9zzxQTo8h/2LvRRty7wqCuC7ASK1PJnPnrwZQ2M9/ioTPQRvj70pAla9qWQdvSe6H73U7VW9/VPSvDApp7uCDm29BuTr
vLiBir3cDOW8BvBoPf1xkDvih4E9JIzoO7j+Cb2KWHC9pBQoPYw1aTzt7Sc9wvo4PUAF3rwXlMu86G0FPEUkKL2qrim9hN3yvO7t
fLwq68E8OjDUuyyV7zz4X4Y6WDzfu144vTwr7+g8BxKLPAJqjTzp/yM9x955vYK2sbxpMHW9zJj3vOxlV7ywlLO9lSSRPGse2Tzy
+FK9NUgVPTe9C71Uz6Y8kVibvRoTCT0OIh89JF9DPaLgDb2snDU8fbd4vG6sD73U1Q+9L9n9vEYUbr3Z+xw9ZALKvJzBCzyV13W9
v0UXPRtW0TzkVmu9knT9uxHNIb3m47a7Uva0vLUNBrq7Voa6LPDxPMK3sjnuqBy9qrIvPMOzHr2WxZm89Mw8vdwl6bznXI29Utjs
PIngMb245oA9PP12PJ708LxVWWy9/JsGvdtsWjphJP86JW2VvQL4krzFNpu86xQcvdVlTb34jqi8uAXvvLQ6+LwAHUk43ygGPaTJ
2DxeHWg9VW4uvRugQ700lWY9aNIQvTE3MT1cRRI9YPY3Pf8XlD3A55k8oUJHPesqZD3sU4K91DG9PWpVLj3Cxro9kM0KvS0QEL4A
aJe9b/4LvBaQnz2s1rU9S5rjvd6ltrwmviK97e1Xvf6n2ryQdAG+sCNXvmZwHb2Ze/C7Js4PvuD5q72qzyS+4dAMvZQn4DxYSAy+
UxXEPYYsqDyivZU7EwQVPuF4sj0ad/Y85wwqPeB73j116hG+uaGpvU/0grwrExS96ozkPSGolj2giEc9aYZ3Pcybhztclgi9Wxky
PRACEz4jHVi97yRfvSFzFb2yZ9G9fygKPXoLcb34osU9mJBpvKR8o7sEddg9MRpfvYjc3jzU22+9x1HNvBzdcjoiJe+8d26bvZRN
N7wqMEC8/1PCvC7ZLrzlC+a9WpGFvcIhvrzrVoS9yj9Ivqr0DL6Oa7A7AMUuvCIGXz7o9y2+VtBpPV24qb1L67c96GBfPX4H8bx4
IuY879R0O1DA3zz9I+S9hbGivI5xKT3s0zs9J9kTPqAuFb24MPI9DXAqvqJDrTzJKFE9vwmcvUvnID0msOs85MRrPVcJ3ry8GAy9
CAsWvSXMzj2enk28ER/xvVUxsT355mK9q/WEvStWZTtc96K9SPtFvv7DBzxemLy9tyf+vWwHYTx9F6W9AgllPUi4Yr2ab0y9mwD7
PS7xNL5IuRu8TvWCvdb3+zshXVM9Oz7qvN67Bb52fQU+tCPnPaFCwr3YlP08Jbt8vY8nGL6JgaU7bW1aPds5gD1eJAI9CIrEPS7r
9DvovLU8jRqnvfWiVLxCymk9fZKWPW2er7y+XIu9dadOveWBvr0S0qm9JEu5vPp9rT2egC690D32O8Lti70KkSI9cDnMu8LM3TxE
QJQ970vrPabYUL40QCO+aKDEvWNeU7wOEz08Sp/qvaHqZD0FGIC8682CPUTiNzxJKJq9PhoIvU36Fr6k8uO893Z8PCFYQb354Ec8
ASWLPaJcFT2SLqG80sCDPWwUlzzReUE99syBPeN3gj1hOLa8ro3du3v4Br4ngiK+e6+IPSgHaD4cKMi9+0aSvF5COL2ORYo9meyd
vc9DAT74wne9fZzQPA/zlz1oZIo+HCK0Pfjl3T1DhVo+BuR+PpnpmL0zABa+1DK/PLPjCrzs72A9dr8IPCKHVz2C44g9FiLCPHRD
kz0hdK69qum2PRR6gzxeBJY8aOvAPXQi9j2dGFa9nMhHvVbJFT3Ymgu4JW+mPZBJ0j0Ab7U9fK0KPh2bhz3a0CK8VDsIvINkB714
tsI9G0SJPR0nprt71ha+q6/4PYCQ5r04ARK8SN6gvTULpbqMawq+Lj4dPcnajr3eKIu9yVSXPaxRIb0LlNy9jPapvLJEU71HhL09
g7OEvJbn2r2sBbg88+AXvcjOtz178yw+Jhn6vR6pED7E9qS9+d0Wvh+pqD0qfkk99pK+vQ5dpL2xJC+9CKJJvr/TjL0ThDG+su+Y
vaAEbDz25AG+/jP5vTSYq701pCc+XCxqvJDB5z3hVUE+JN8xPWzWIzy4NIQ9PdCDvboL1z3wal28js7nvTRO3r0Nrig9E88Kvcgr
zr0OoSC9CZysPXoOc7zwBPU8bkxKvVvcKz2HMmq8CUYYPPO5hj077XU9tlBRvcwD+7wIJUI7VOEuvhPHrjtCnrA9c3pWvcppk71L
DSy9csu2vU4n5Tw8iJA88qsMPjirDr6+VtO9SfbEvGuNGr6Q85w7zg3fvIYpMD0mlbM89iDLu76NRD68GKM8JgzGvUeKbL7waGe9
5FoWvMb5jr3iBYM7PUEsPuqyib1g4qC8FFXwPXn9S71qVC+9+YW8PV4rDDwZ3TU9ytMWPc6O6rzPvga+HNZNO5/LXT0e20S7x2fO
vEKXrby86RY9XPMuPQKvBD5c5ig+LMX4vXBx+L0+ieo8usIlvhtrI74m96S99MAUPeJcEz1XXC6+kQS/vU4PVr3aaRM+W+6uvfgU
773w3YW9ttb0PMfqL76KMwa+f/zhvGM+VL1Kh8E5D54AvVoy1r3jDxU+q17dOyTevj0Ceyw9JJ/OPVwfzzsiQmg9EoDGPdgT3zs8
c729KpeIvGfZmr1iGvq9tbNSvRnONb1SQL29W6WWu5Dsjr0ZnC490zb9vRwggTnZCra9s4FePdwWCD4teKO7Hq0IvqCjBDmtzWi9
RTDqvbdciTvXzS6+Cp94PNA69LtaBcc86cwcvj4NUbyegOi7O7BHvd5EjbxUtDk+wV1Dvv5zLb5vFaA8v6DQvNQ5VD1UOMS9pj4q
vCq+OTyImGc+B96RPRJICz2kZQC+dIbaOwf2Fb5Bo168v3yIvMqdQr2aSrA9YmVgvqUHizw7wt07NIVYvbYlaD02qc694rRwvZIl
X73Z5zC+izghPsvTI70KBqq9XIrnPTHH0b0hGqy8DDISPpMAQ77iKy6+LkjavQ4OE70S8iW9SgctPv7VRz0367i9GIN3vNwoLb6Z
kAq+NItsPVb+xL3+UPq9KpQlPqPl0zyVdZW9W8BsvMbh/r0eeDY9nvThvGWq2TwAYIg98p0KPUElhb3hAbI8QMLJPDRA0TwLlCw+
MBWEPWqMAz3fLiY9H0aePWXGWD1IRCC90bvwPT2/Q72C58o8tQ1wvTLcLr3uHR68mzB6vYv/dT1KpWE9Y3qGPYxnUTyVGeO9lcjU
vcH2472Z87U74yPgvMU5OL1E/wA+elT1PZ0XdL1TKYO+qEg/Pp5rVTtqmI29RMH8PTWHzjxpKr+99CwPvmHz0z2ipSs9Tl+nPU5Y
4joCYF28kSGhPbp76r2QDNE9rkpLvi2FAT28dNW9erWMPTCgnb1yXo69WOravT6Lxj2cR/m9DyVjPR+RaD33tqk94V11O7qzB75+
78q9PsD4PB9Chj1ETTm+OpTjPYT5ebzpoY09akjIvV0LC741f4u9CMj2vObSyT2if/28xB/PvWN47r2BPhm8HgzevSpCbrvXV+g9
MbamPO6VNz5c5/S7Qxc3vTF+tj2H8Ia9S/IMvCo5Cr2zCHq9fJAPPS0pLr4lugc80Cn9PaMJ0rzQ+gc+kg8uvmn9n7yQpXE9mkAQ
PmBjg73kNTS+lh6xPdxEQz37nsu9IZgzvayEAT7mfJs9mP1rvZwRCr24AE++5+RLvAdQaDpRQO29RfBYPJuOnb2quoE8WFmkvFeU
y7zekHe9qWQMPn1S5zxlM589S6wKvX1D270D0Hy9NhBevexRlL2gWgU9E7juvChza71ydN08P+zRveU8q73EM809pN2rvZjujbzL
lLI7etofPqqiYj2+4Q4+oCNIvS+x4b1Wr2C8JhMhPUQjJj4FBDE+Lx3ZPNocmL3CSbc9NvalPWP3MD0QJe89YXPLPKk/JL1EIis9
upGzvQdwHr3iV169yoUnvUoAxLzOg3U8dYeKu5OAijz9TA49rmbivMdfjT2u+BE+tQL5vaFDUz1m/he+FtmevH7pXL1qqIa954pG
vRt3gD0SPr+9JnXgPKcbkT2/kd+89Q+qPKLpwDzf8eC9RgYUvphLEr79k5q8I1EDPLOo6r1ai9c9EtmNO3hTUr4QEVE9Tp7+PLT/
072I1OS9iuJTufe22705P9M9m/HDvFa0kbysO/i9Glm5PFw/1zzFoPa87PIBPZ2rVj3cz5+9efrEvcMZqbxQMxc8yMEhu762gL1M
XFs9zBcgPS5aHj1W6uM8f1z/O7GA/bxw5Bq9Um6fPX7h3DpZUIk7Gl4aPSL0LL1c07W8MVy8vVKLCz3WjAw9pbmJvRoaWL2mmOu9
MOJFPv7a/T2SCaS8vZ9xvdXUmL0iiKQ9xwCJO2nBnjyMMzc74qIqvkRpyD0gBEK9ZhFWveAWDL7NGJK7qsS1vbZ01L3VxVu9jwKF
vBUqAj6NI3E9iVPmPHBYAT58eXu8WvMTvhXhE7xfS1w+amKHPX6ShL1oB6Y9pLH0vULHcTx56Sa+fVvJPTLJ/z1vQfc9vfOGPSOY
qbzIWNg8z8sVPrgaOz0zqUA9314bvSyxYzxQVXo9vfJRPC3GkT1MaMo9k+yzvG37GD1oItC8kz5KPbpwWD0yEQW9TQTavBfeOT15
PE68F3I3PUHrW7vQkgi+LGQwPoCgAbwFgz69L7pcvQc7hL0OGwo9g9LlvJw3ejppGKY8LfK1vcRSgTqanQU+X7jMvSv+DTzQOBq9
lXWAvej84r17TFi+r1biPDDsrD3ISoK8YK38vWfM+ruooR276sJevnLFXT0Kxt69+HLLu/T4Gz4az769ruAzPKZW/L2DVIe8tNG9
PaidNrxcLdK8E1JZPALzaDxQCi09e8ZhPXd0hDyw5yA9DqVovbExAT3RKRW+URusPUZPIz4mUVE8j6oFvvh5ND0+keI66FDpPJ1Y
6TwejR8+htwSPSxRDL7Wko89I1L9vKRekLy/xlW9sGOmvfarGz3YEU89yFLbvWFExr1iFau96mfwvTaGWL1Tfhs9vb35PHmxdbxh
CTU9iEFovpe2Zz7Qj2e8l1kCvpw22TxSZjY9Z/QXPYx4YD0gOIc9aHK+vQgkJLst0te7bE0Rvmg+7z1fzaW9QD4vPZxcAT3oR1i8
QD+WPUMcF77QET47KjLePdQhob0ONXm9kQEVPv2CBLynRZy+c9tNPeAXfr38D249b+mzvRefRL0CLn69lFLPuCcoxT3tvlw9X1mm
vVKFaLzYr4U9y3K7u8/1Fb7e/y89fJjePBb8vr2oQb89BvdFPWE2yzzF7Hi91IGqPWGNE73yinM9jHimvSj8fDygUx88lfKOvGQM
I73mxWu8sIvevVlTjz1wfuA8xIvBPd8vJj33dc29ud0WvgQw0Lv1Cr+7Q+IRPTOORT4eFpI8ViwsvhANHj4HpUS9yhRLvA1K9rzC
tQY98J7/vW2aHTzl2VE8YT7fPZ2YiD019rU7goCaPQ1lNr2EqfA9R0CxO7A9K70cXgW+ok/iPAxTnD3stUe94myMPdJyrLyKtzW8
3LOqvbfPHj0qqTE97guQO/Hdfj2VPCG9IQpGvtQNIb5QGPW9t+9EPGhayz1i75w8EsrKvUG5A75GVcw9HzzNvYCoNr18Fx09eN5v
vdwDEr6Bitg8e6rsvc2B/r27wVw9CEURPULSIj3Yua487pFYPQqFCT0eNCq7YsUyvbrfp7y3JPy7CO4ZvSIfCj1iRXC9eaH+vfTP
Jz2DB7m92kQaPU4Oab3RXYk9lK61u46wRr3IcpA9H6uOvWFGq7xQZ4g7Fv2/vYZ/RL2yvN48wiaqvRFBy70UOUe8Z1ylPYuhYrx9
/z29qEiMPdNHaTz+PvQ8WOuUvdo/XT285ji9mPA6vbM8VDxqp789LlMavTNF0b3yqEM9PmCAvay5RT2T6CK+9FlmPVjsJT2yt849
ANGhvfRi2b3d0gg9PFlNveRVhj1wV4k9Pu6zPYh4Tr2rLne9cD2tPJGrkjo3O5O9ZPWvuwf45L3xRBu+yqORPBV5TD0vgq28Org2
PbEWH7yD6jY+6UApPWLBGL6NOCg8GmcLvvEQ9Ly6UtG9dK7BvT4lCL5Moha+EtcMPrkWwzzBjBg+cYV0vAGuzLsR5nE8KARfPbmq
V73ujaw9NqH3PQ2xO729g3C7pwulvEbihDyhw409jl8pvUyhCb6vTiw95CvtvIPd+zwigvM8VvfhPRT84rx04dc9N9L3vNPYQL40
XOA9zPD+vQo0O70ot8G8ixdmPULZcDxIuR27rlAaPVB60zxxpc49YCzKPc/NDb5nxqs97d8NvHetWjpX+uI9+f4PPVpzcD0dZzM8
zmcvvYd0ZTwW9hM9K/h1vdAwi72/aZA9SLIiPrQm272MwUe98w4GPaRoIT1k+5o9bLPbPBgwh70G7EM9QvT+vWNNJz2KjE08zz1X
vdK3gD0+ftq9DJGxvUPWvzwnjtE9ASCGu3HO2L1eU/09i3biPZRgq73TmQE9MtoaPflaATwkwGi93j5wva15Fj57LMC9aPV5PG6x
7bzLnSw+3HxOPRZ4ML3VGJm9S/IWvenAyLwNdkM9uZyrPb711b1JHL6915UFvu8I5j3qiLO8h+NTvb/JKb0hGck9a5k4vqres7st
KDg9RksquqcUAL4CPLe94u6dPQ5DOj0PrgO8ifqfvY4u57wDHvs8prXivPyY7D3N+qu9Jh31PYLrXr3gdkW+DS7aPXgPpz2z0wg9
P5l9PXl0ozsdVbs9yg4xvfZp0b0gRQ28EoTlPfVNujyq6DI99z3dvY45ej3+OFU9QHaKvf46PDyrH6W9yGE3PTRV4r1CzuA9mEx+
vDZDb7z5bBk9E/KIvW4mkb3ML1s9aujvvd4S1rwILqY9w9z0PGvYqzvZyZu9n39TvfkpWjwtW5u9U1T/PPD5yL0as9C5KzAdvp3D
NbzIGRy9+A8PPvzcer2t6Fo9QEGdvTiDCr5KBWe96HTRvOL5cLw6FRy++PFRPKLluD050PW9Kyktu/I62D3aosU9NhKpvbOPhr2D
Ixc9xCS1vNJ3i7wfeak82Wy7vN5pHz0BKQk+VARLvVLe+T2Sn809N5wnu5lKkL1lvQ08R9fNvRInKj0bGPc9lk0BvjIC9bslLNm7
4NTFvd/GRr2yZSc95D7rO3ws/r26tSo9lXpAvmTUH75dl649ziUAvNNQHT0aXlQ9cn3mvW7/tL2cKiA+g7cEPeQ1aDyNBjY8QyUK
vlemYL3CrUw9ERLEu2EFhDxSkbc8XexQPChbc71v5lU9zvSWvU9imr0aEda9i86OPXpnrjlo1TY9nV/lvcSeaL3u7ci9psMvPP0P
uzyw17G8FfRKvcD7qTwLMbs9Ya7nvdLKtTwuw3M9uP0Nvv+8Rz2wQaQ74lD4PBppdLwY2q+9s6OIvD3curz7Qk49MEmaPOi/Q71s
wKY8NT+aPeDqwL1FUqi983MTvs/DYz3Ga5w83or7O+Xx7r0agAI+nNWaPE49zDyjylu9EtVnvW000bqflCw9qfe/PM7EyDmnA5s8
RoaSPV52Rj4Wbfq9yuvFvN1NNz48T+a97vKvvU/0Yz3o/te8qEIvvberET6tNMy9hlxpPjZu57zSvom8Ks21PbQaRD3KW349ND6M
vLGaKz1ux9C8iqHrPNdYW73iS4W8Nr3+vc5toL0F2dm9YqgqvP01ND2LKTg94P1bvaZ/I76i7wy+4hulPToOo705EB68M7eGOw+5
4j38zSW9MdZBPJ6w3L110pC869GFPLa4xrxkQDQ9IGptvXjk2T09i7e87t4zPn8tSjyKRTO+0TykPexpsL1FEOQ8PtoLvkxSlT2n
RBo+Z76UuwW7rDvqn0m+1K3UPZkQmD1l7zK+QUIivCiCWbzW8LM9OBSGvHSxUb1IgZ88FCIKvizvsz3plJC8EAhTPqBG0jwyytG8
LN7FvYRdtr3Enp49VfnnvCOjxLt/yCs7vlshPkqwkj2V+Wg8ZsX1vNEQ/z3n7zQ81kGaPLzhyT3O+/89KeL2PYYcaj3Y3V+9QJIq
vgsMFL6xifq997UOvT5WfL2wWxG8a3iLvQBraL0sSj89dprfPOdMub2Yc1Q9+huTvSUVa7y4JJW9nFXovZmp9bxOnC690M5pPWhD
7T0etty93vWHvbCuebxxbS69yLwWPU73Xrwhif09LCSLvlJ5Fr4ujri9Z/Eqvr6EE74SphK8KOcCPIKCQj6RqcE9XvXBvYa75j1e
YDW+sM93PYmjyz295nC8VHppvQiOsD1B7fI8AZJevYHQXT0MPdW8kbOkPcgjm72WNJ694qE7OrmSQb171XK9aoKJvCBqRb3GjlI7
HvFdPaxAUT0m2e09aK3CvPS8fL2HOZK9fkh5PFS2MbzAlXU8EqmFvQAxSb0eX1+9TU+5vG/0kL2MVdy99qFXvf16f7xd31O9DedW
PM6Zf732kaY6PhT8u9/HLT5uIjA+CIPCPSxl9L2YhVI98sT5PDgrCr2TIgy8cgmTPK0iBT2svJW9exlevumHqjzQZg++Yt+3OoRz
uboHN9o9NKKNvfqeh72CTg89VwuYvQExFrwIK689cAOivYjhiL1dISe84w60vJeF2D1qffI98rgYPdK0tL0w4iM9TEqyvdl/n7vB
BfU83L6TvYurwjyy4BG8mh1yvTah872E6g67XjRavT8dTTy8MJK9PaaavWfWhrzhKqU93a/OvQfy+r3+sSw9quMKPBqccD2O72u9
jbnEOrI6Db4WTb49gW+iu1tUybxrWTi8d0yIPJjBKr2Qk0M7E6RLvZVYmrx94oE9NtCRPVrcg7wjNwy9KUvzvEOWWD16h8m9s9I7
PbTbWL1gUOS8SlKkvXEbpzvQbjc8bg1svbBuebx4f6O6Nl0LvXQ6r72QR0Y9NHoovUzhuLz1xIu9uRsSvgyQB74cU6a8Q5BzPJPa
5LzMx7k9fmpJvdJ5tb1C7g09mcDUvcB/8zskUMI9Fk/kvTDJAL72Yfy9cF55PI4gBb1kwM68iQRFvZZyhD1OTiK9Y4BivEYBZ70e
l8U9NYWROa2dWLwmK9a97Nq+u1icRb1nunI8/bvEvcrjzr3ajRy+srYQvdasMD3QoLU8QWbrvFtXnT15tdm8bh1VvU6CeL1nbgU9
RbsQve5byz1+upW7B4omvs1j3zz4Pn+9xzR5vEjInjtwQBC+79LxvUvKLDzFzCI8QAcTvdSNSz15Iqm8fUi2vV4lVb1P4JE8Usl7
PbEZij2ctE69HvV6vM2PGr0ulds7TSdbvQwDlLwFnHa71F8QvUZrNL5XzY29gsMdvUjIBz6Zd288yeWbvcaHoT4Ud5U8YJ/ovcFS
rbvm/fA8QvI7Pc8k8T1TJoo9nI49PV7fR73MNJ090w1KPtS987t6R/q7w9oLvi5Dtr0GqE89Sq4iPSy8br3450M94HsyvdnnGz01
oLm8o3uRPa1Dxbw+o6+98cVgvbNysj05sGY70/BbPPfCZjr56cK99tb7vCp3qbz7oK28ObClPTDzczi8jz8+ldCDvfU9aj2oFeA9
NQQavbzyxb0CRwU8RleePHpvPz6QmzY9++QWvJvmXD1N00S9qFcePRDsCz1Cz0Y+QmCHPHvBpT2v9g09eXNGvbOt8D341nc83scC
PMBLyb26ecm7Gq5APToYQj6k0Z89Ar6PvVgsGDxYkvU9fYvwvTDCW70aQhE8EjOIPZof4r0eK5O9o8mkvEB3U72OI+O72Q0SvSbr
fb2BrSa8aZe0u2Wrib0bIP88UPmlvZADIT50qpu9zwTBPXgdRr2QfLY9Ay6Zu3BNsbyJKrI8W5OXPHJV8bvtkLi8f37yutzCH708
W4G9wGMtveS96rp4TFU8UeyAPakV/7vyYZ48AtiUvSTVgL121vi7HLuLvbIhpDxPdbC8Mnvku24PkLzenCe94E5FvVqXKTwT/+87
6+IPvep4d729KBc9dawJPAYgTr287Dm9wF4IPdrdjD0cA4C9jGBtvWABjjy33YS8PgQNPcvDlTw69Zu82hoovbCX1bzkV5s8cYAM
vU8hVr22DM68g89YPbx5R73svFC9QN4pu2RZar0ugA699hgrvGuicb1SBCs94L0fPEOypb0nhZm8KgjOvKYLObxAuho4fEHdPJIL
czx3AKS8BCAlvWuOh7zaPaa9RMNXvQZC7DxeLnq9GQ41vaeV6LvIKgw9Nv7Ku4hfHT1uoRi9a2/Ku3Ph9LxsILc8xDsZPVe+Xrzs
0re8PSQJPPgZ5jyEdqi81tTtPNnklT3xGEw8ouhOvcc2Y71HfWK9eO5zvX1Ji73UXhK9G/yxPHKro70mEt68VLEEvS1ARbpw0wg9
Hwh8PBaUYb2nXwo8tBOYvZbvAr2Otgo8gLpEPd5GYL2LNpC9vFdWvYE5hr0dFGQ7OXHLugJQk7wl9V48gtw+vasXrLzqMQm8Zycg
vYIOPr3SChC8YqhYPBN5CDxWrMW8OFu4vDBH4TzrQYe9TYEHPZPOJjy2+xW9gqlsvSm/nb0aLsG8xftOvdjc0bssN3q9xlejvfsk
p71HNAi9NGupvOz4Qb0G7z69dEqfvUxLvrwl01Y9RNdFPHtoG728RTa8qBYmvV2DFL1YVty8wnG8PBHlkr0thBq9ZvLxPJY/WTxU
qQK9eIB0vSHlMb1mHhQ9mQP+uwDyID2aKlw8FbFovLYLZD001ug7pJnKvDXlSz2mU1K908QtvRZDXb0Fqww9WgroPMrJML0xsqM7
H0kSPcjgGbwOZVy9RhTkvHP3uL3YSfS89q6+vbd5v7qYBl29B8WDvShMzjrq9+i8srw5vdjgBz3Hulu9pjnQuiywTj1vEhk9TPgV
vWl3qjxarJk8glo+OqVNUz3/2fg7DAJuvEaPET2JpKC8DO/iPKoa4zzuALA8pj3QO78uAr1pyaW8a4F5uWKUSLzZB708gChWPYpn
QT2HbrY8OVJXvb6nmzwOTqK8WBuPvWpjFT1y9Y29v1qPPMN7uLzPzmW9KFVVPOJwmLxtaIW91SafOwkTJb2muZw8LeXZPIi0Rzw2
WUG8Gf6NPLTHcr1tYxi9roxYPewvoT3/d/S7M4iHvHWmYr0yzKS8ODYivaQYVD3stF498sdLPJgRKj0OcNe60tkrvSZqS73BSRg9
eiGePIaiW7xR2Xi82SmDPeh/Aj30FIW9Ax27PGFCh71qW0M8AWIMPOycBj3F/tA7Rc4IPWj5G72/CtQ8SueAPfUK/7yoajm8g8XQ
u36CuTwlFos8rjmLPLuSuLxA8DA9IK7svOy+ojtdTUm9UzM/vVgx8byy3HY9OeYQvcwJHL2iybc8JqQ1PWSGFjkjU548m8iBva2y
HD2DvJo99vwJvlTx0b0/5UA9yt5rvWbm7zh/dJy9mgi3vA6TQT2EbOs9BwIRPX7uorvHIkc9kASlvBBJKz0kvFg9blhevd9S7LpS
IAe+GDJUPaYtaT2IU4+9jApNO0po2L0vrIy9Dku9vHr5Ir0sO5m99NjBO+/DAL06iri84aAYPeKekrk+XYS9PB7JPbACKz2ZQbm8
WreMPSKj0j0Pi0i7zbllvXSd7Dye94+72WUOvqc6HT0+DuG9qVb0vFYsMr0KyMM8rt2UvbhbHzwzdF49SJrwvOhN/jxbuKi8qP3E
vBm+0juAflY960J7vaEwEr1zGWe89SOcO6/V6byDkEg9ePzdvSZVV7z++z498Qc+vJdwFr3UPoA82GI/ulBWtj2XtRo90JZ0PQhD
Fz3li1w+6iXgPY7zL71mv/m9vb7tvL6Z7b3PGFM7oxgPPdINyLse5WA9JJ5tPZHw6b2jKAi9tfqUPL7De72UOEs9YhusPW72ojxJ
5Sk7kfawPBg+4L3qEoK8yfywvAg/lz3fjxi9e5qYO3t7hr1+iss8jLaSO0MsCz0mLfU7MvVAvYxZwr3UWDU9n3VGPLGp2DxAPz89
ybxcO5i71rvPpL28lFgGPVY79D3U7+888UOCvFVP1D2QN7A94riSPSxXjD15fvo97vAuPIlDUDwAkKA9X4w1vbiJiz03LKq81+cn
vW3u5b0/Dra8AGMAPW7a+ju1tDy9J8ikvYFu3j02uBS95rhYuznO/b1/5+Q9Up+Uu0C3g70Nngm956V2vFb9rDu6GIu9avVdvOT6
7b2GEFC9SNiXvMOELj5Dlri9kBQhvGaYOL0kOTm9K0HFPNKllz2DBCa+TEHFvei6iTybwzG9Wx+iPgb3aj3xc109ElO/uypGVzzQ
29+9VEXpvb+5Abz3Hji9ndNOvGJW9L0m1gE99mVAPZUaqz36PSq9XMe4vYBHu72qGtU7h5QXvDZ53L2MkII982kVvIRKqz0A8cC9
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
7ynOPGDGKT5aq4O9zHqOOxbLKT3VtHs9cyswuxd3wLymTHY9lsSOvI74Nj3RrBK9II8ovRHFUjz3pl49HycNPVdnNrulMtg96y6f
u8inCb5rjJ88uOSHvQosrT3pt6687mtcvQsmozxIsL69Bbx7vTaywLyYAf+9FGE5vSXzfTuX93I9cbLWvcO+jjz2RWs9ikFQPJ3d
MzynNNU8aYV7PTlPRT0vXwU+vB1CPZVFNj3nqRa9aQdXPeSiIr2rtLE99vs7PUeIvj2K1Ug92XaqvCb9Nr0aeYc9xH8svkr5Wr1v
U7+9a9hMO93YFD5qy5y7YiyKPTlwWrwJ5jQ85nA4PZUWNT4j4ii++AWHvgxynbx0Doi8AvssPtK0Aj7YnzA9C4vmvcyGrr3pVCW9
G3MQvBkoIL3bTYc7Q9/ZO21Mv7ymfpI9JhiPPQYYDT3hAVe8PXrjvA+0+rzWz5Q9PvFRve3yML38LcE8LjTNvSA3Ej4cAt+9sBVm
vSLVM76lYwW+OFPCvDUacj1LzIm9A2aSvad4MD4Aiy68f88GvibEvLziPaA9RCY8PbtQpz1KaAG8JrPGPcg/gT25Aww+GBadvLwJ
j72SRCK9AyIuPah2WD1rRSI+JCXwPTb9jzx++Te9KYYAve1Qm71FVyq8YXoDvi6UVbwGbnW9inBrvbdJBT2axIs9Xnn+vZbxa73I
MGO8Ir+cvO+tIT0fY6y8G/wMvqVLjb26fJw91RraPPQdHT2fyoK9/XUCvYODpL0Sqh487DCfPd2JBT7+1qY9Y8JMPawDNbnG1Gs+
XkbEvEaCDr3qOHs9YEc5PYMewTvyqH09RORpvD0hWz2wNFA9u2EhvF7APz2DWIy7+LaNvLqdOT6U+wc8KsomvUxeTb1XyLi8EsDi
PBQ0Lz1p0NW99feavTDIh7xKTkG9R3JnPK3yND3IeRi9qwsZvA5yor2MkAI9G1IdvevBDD1WKG09mLLrvWQ/Vj1KRUe+xumgvVlY
3j3YpYo96yfrulDUHr30dGg8RgM6ve5snr2BfS++KhcTPormWLysKF89DESqPKBZDjw0C1M9ucuMvQJ0PL3pJom8kDakvX2h+Lu9
G6q86R/6vccIrr14TzO9Q7SkvA9cVT0LGUw9D/MuvX+CGL33HkQ9CvUXvd9en7z+awm+Xpi1PWpXQTzJw++8ZWSsPH5LSb0sva29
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
"""),
    'res4.0.b': ((32,), """
RXN4Pew+/7uoooY9vkpGPesL77xDYJw7avqCPLctpj3kCIm8GHYHvQQjPL2igp+8S36FvPcMjz2wQZi8G42VO2bPh7yj3zi9uDTC
PG4TsD2gufU8wng4vZLCZL30v6K8uMQgvWiaiLyIJ4Y9Dy1WPZh/sjx10Ga9zQeYPOJdbDw=
"""),
    'res4.1.w': ((32, 32, 3, 3), """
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
HaNNvR19LL0WzCK9pOLEvd9GuLrWUO291Nv0vJURwL3sUOa8pveIPL8EL70xMwm9A3l8vJGZHr1cyYw96M2hPaK1nz2kc/29X5Ox
PDpvWLzInPK7r8+1vUAmAL2UEbY8xMrRPZhDz72whfI8wruvu9xx+Lyn5Zk8djhRPBzVQ71i+Uq+F9KzOlRmzr1GGfc8BjXLPCbM
JjxYQXs9cAVwPM4JWL38z169Pv8ZvSl+Zr3WQ6s9LlkvPXI/07sGAvW782tCvdN6Nb05JOI7uXcAPbr4xb3UnBe95BWZvd9ZFDyM
beG7dtiYOhihIL2Ng6U9mvCcPbOvjrw6iCq94tOIvWrJcL6OfsA9PkOXveJLlrwk1SM92H87PPHFrD1w5S09JmFLO+devbzJVqy9
5PeCvZg0Jb3HtGy94e2YPMNTSj3ZNzk9CkIFvVjqn7rXjJU9AUUvPUzzrT09h+I9+B7bPfgOVr1HIau9ijjAu7mJMzx6lsE8y0Aw
PQF1aj0jf2W8FtYPvY76s7wBxZK87htOPSbSJj23Acu9CeSHPbwuar2qeZ093fJrPcNfXj08e/89Z6w8PhwzNr5x/YE9gZkoPit1
hj2FMDg8NfytvQfRVD26pr49U4fKPSis2DoyQ6Y8AO8dvkMrpj1PM/m7XNhHPSZ9N76D+HS9xCYrvebpCr2ZDIG93mLAPKpfWzwv
aNW9dsT6PUoCVL464pY87+iUu8pclr3gJ4I9tsxGPacGGb0UJjk9Je66vTwVAr2fJKe+Qj7/PeII/73NoiQ9mmhoPGQnuDwctIG9
zM6PPFCVVTuAT4a9DNCCPHnKWL1y9Kw7bE/aPH0UXDyrkrS7qP9zvNq9V71c+Cu9dr4Ivqx5zTy3hfm9VM2fPCAtqjzy5Cc8mONQ
uIDBGz2hIgy+8csZvs7C8rxyJiy9BG5BPqwckjwN2Z49cGHpPaEUXD6KRFG+zECLvR4FPrv2iDq91+LMvZ/9Ob2CCgA+hdzGPFks
kj22yA69jQFPPSg+sTz0Iii7hxaQvT+EfzwHTsu8LlPjPe29R73+9Zk9wHoVu1uTqrxETgq+ESk8vVB9lz1yyy88laMMvbxm2rwC
bsS8EmZpvR5IBT6cRGK9tIW1PPyaLb1x4GG8r7JVvRHqwjvyYae9JD0EvM5Ua7yVls+9FtwjPcVpGzumxXG90GCGvAjAOb289Eu9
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
KjeJPAb8JTybJbW9eG7AvSAJ+r25GuW9orCDvWipuL3cL+29gsK5PZZQYr3MGMs8KLjdvQBcTT2Ut4M9XiefveLwZbxzNcS97CCl
vDM/yjudaY298asgPR5bkj0FHZk9lzhevpwiGz2aK6e8mv+BvUaL1D3g6Ys91KetvYZvCL47bea9MITMPVpNqjrX+uQ9D2K0vXRQ
pzziOKm7sDGNvSr0Db7RWLA8vvCMvchm0r3mTe283kHevZ1+Bb5OCae9t1e1vaTmIb6i3qu97VzHPLOQersqzri9fWqyPE00Qb05
Him7AIdavSMKLT1vjQg9CvlTPSgOGz2atsK804dCvu9nFL5edXw95nj7vbINFr6N5ZY9djOpvRD1873G3DG9R4RUvcZ1V71L6XO9
gJbyvczOCr4eRLS8CRKEPYx9ob2Uwl69CnK8vL399jzQOQ09zlclPRcsAj5F7z+7voC5PC6ERzy6+EU8x1ccvZoBIr7cNHy8eYTW
vSNlh71qv4Y9bnU5vjYQzL0rKEq81SkGPVWQ3zwYe1K9Pe/HPF3X+roqzxk9zWsjvQu1QL2SZAo9pMZDPYCrUL1i2vK9qYxxvUMA
KL6L9sQ9QQQPPpwDIb1TIRC7ma0lvcl5BTxRsvY84UxePW9WcT1sbYO8KgjkPDgFvroeLaq98N7WvAw/0r0Vr+m9vpZJPXK7JDtP
RRi9X6ZQPbJf8T0Nwq89CQv0vAvc9b0o0o68K/JrPZ75ZTzPQMC8sAcgvq3e4b13J1C+klsqPjCGnj1JBSc9khcZvqUIzTyygrW8
ntYkvl6u1r1534K8yNhWvjQf8LuyR6w9LIHHPXZNRj1BJjG9AhTDvcyJWDwywtO86ydDvepy/DwjXxS9LIPru/nFYzzRqCu97PEp
OwebST06ehc8nHUPvijCNbx4fQy+On+ovdkl0ry3uEO94rIEvkmVo7y1C629+TravfJgej3VyYS80qkTPv4to73vbZi7VoD4PUSy
STwxeTE8QKKEO5RJqDyP/h08M0m/vXWY9jwW3409bGrXvL4tiz1StY49+7zQPECZ2LxAg/O9Sp4NPnzgWD0Ezda9/v0uPihqWz3f
90m9Hu5mPbHu4b0aOo+94IojPLBi473USra75jpVPBBpDL7lCpy8DrKPvaJU8jymjJ48I3+2uxbNjLwzWJy7ycChvdIacb2eTUu9
0OwDvCDCjrw5Ug2+h+DyveeDpz0ovxK9VBPDPQ6JQb2tNgy+WvwDPRyTbTzUy0A6cpx8vVlXLD3z+hY9moIVva8eBrza0Qu9A5qP
POaMIT2G54E8mdZPPYf3DL2AdIM8dWsEvHY9qzqB3lM9noafPcwisb3uHEg8zFCYvVgO/DlEtzk84G8OvlC3kDxSp0O+8EUKvXZC
az55ARM9N3UHveJ16r2bRty9WA4yvuK4/70QGzc7CjXtulDxpj1GCYm993ypvWJGfL3mGdK87wSBvXZH2zza1os8yikOvCo+8LuY
CkQ9ZoUDvZcKKT0vBg29joRHPfarPbyZz4m9HDkYuv6dPjy8gRs9se00vQbrlL3Xffa7K5SDPZb3Tb156xO9fnEpPnk2Xb0YyjU9
NJxzPYaI3DskzTm99cTivedd6ruwOo89ZoySPSKO5j3RBW09VnqjvbKNHr5dCLu9HLhOvpu3Wz0Yn/e8N4Cuu4g0qjw+UIu9GyAl
vOumFz2shz09IOL1vVog/DwMP4C9b7VDPTY1dT1vMAc+6N1FPcaWoby8wEC8ydk/PRjtub3SdW69sExqvdYpgz1fTSU9k+3kO/3J
EjynCEm9Xxv1PRmDo73Vio49QLNiPDG8+7wUPiO8rgsvva9WWDw5qDg9chUyvUj8BT2gACk9EJE4u2PWkD16BPO9LpECvtgpBb4+
vMm8hER9vXA6U732CJu9h7Y6vZAvcLwcIvW8GAxCvTtchL07+he9sodivMY4nTzhODG9QVjHvTDGRL1AONO8yKygvJy0rL2uJ+u8
30nCvau+1r03Co47rU7AO06ae70wbsu8GflCvX2oDz4/ZIS92uASvkp4Xj3wgvQ8b3devbdFrDxw9kO8xMg7PcyCZLzqXuE8dgKT
vHagVDzoJ229IHpZvdbz1L0n85+9l/uHPIQ6670bMFA9TE8qPLQLAT2zBTy9iDGsPZelcL67TKy8bJyoPQUUHDoMqmw9krcXPmQ+
+z26cL49DOwMvqqBjT3WMVY9OiLOvKg4Lb1JbFg+eOB7vY9L8bv0evM9EQl3vXYYXj2aDC0+tliHPX9foT3KKPK9X3ubPQy0O7wZ
LE+8q5T5vcURvj30vAM+MEitvAb/0D1YYu86J0XGvdgYuD1zgu89mz2kvTiQrL25H2m+PcxkvCGFgr3Iw4c8UlWMPfvFD73D+xe9
6pBBvVq977svGxg7oZboPMuTobtkTio9ERAFvfCS07wAZwm9KHBXvdLdFL3ccuS9HwGZvNUXUL1Fw8G9+ueQveKDi7sh4B89B+pd
vlSierxNkNS8P3E1vSED1L1QKfw9SzyjvEO+vjwwRCc+Y07/PczOGTy6wDG8xR93PcOREL7WQtq9+P33PVwB8b0sTca9VkPNvLjt
u70KNam9moGwvKMVyj1QTLo7+d2BvS8yeL0OVmo9l+eyPWiuyz3kT769DZQfvTV4mb1VIhU9UiYJO/LSZ71YrAk92nOOvVYNtjzU
I/482ANfPNJSz7pPZ/O8d6dSvDjrJb0AY/Y8FnQlvVDz7r0d4Je7RvyRvZrDiz3LBQq5aVKEPeaPqr3XCSg9HhxFPaO1Y7zWgzO9
/jwBPOhvXTxa9bW85oVJvaUHRrye8Rq9srGhPOz5iTzCAOQ92YqFvctgEL3UIpy9SAEzPYBF1TxE6fM7LLNCPoyHIj0RKwc+wcMG
vuiUCzwGDsS9WapOPVnRSrzXfJU8euzUO0qytb3BLZ87YODZOyzcgr3P0AM9WY40PP1XvT2RQzU8z3w8vd1iKz4fw4I9BWwuO4b0
Mj1H1bO8VvBhvdHH0LqitZg7BxMbPVMnzToE2YQ9az7RPP6f8zwpgru9XlPAPeZWXrzbaX29lsDnPckMBb3AiLQ9p1VtPc8OtbzI
8bm96eRXvVfM6L2Airq9HUBIvZpIhbzND7Q97OYWvuMdXL31PCW+GGL6Pc5Fo72yIlw8ptgnvZhPqD1LpK48HEI0vqocrjv6o9S8
ABqzvA0VBz7eJAC9DY6NPRqlFz3VpYQ9dOw4veIlQT14L+w9ugG/vUAflbzrdWO9ex6NvTwthb3/wzO8xJLxvI0eeD2nrmq9RBiC
PROepL1kP8899X0qPcayGj6U9rQ9kNskPcnDQT1w7ok902A9PaypmTwuMQG9YrEdvedhBz0mhqS94neLOwg0q72Y5q67q8oUPTzg
STyhRSi76kXfuznicb34EXg9dxC8vSE3/71/VQ09/nnNvM+SCj200oi9eqr8PQotiL1trqw9MPRoPSm7oj2gFbI6S1ExO1LF3Tzb
et29HE1LO/+7nTw8aga+FADWu3OtXb02Cem9ZqK6PMfDuL1K6jM9c55mvdRPGr54wzK9Uvv9vUKVyb3Y3f08uj17PPfkwL2+QZW9
9lAUPbl7pbtxkiC9RJIHPZP+5DwL/HU9P/0HPY9bNz1nve87ySYcPbyjRLsszR290oUTvUmfUr0Bv6y9ryyDPNrtdr1xSX09vWiF
PVAx272wtDE+UqQrPq3eKj23fie89PpAvCuB3rwoDZg8LpIMPVNanruuiKe9TksEvmIRwrwaPRO94xmevf2S470Ormy9E8CAvc+s
2D3ZwkA8QPSiPMdwFj1EBLq9HIFAPIYpwL3sqvw7TGcbvp97Cb2K+X486UubvUu+mT0GXAY8KAjBvUxx8TxZ1s68Me4CPtF3Fb0G
Elg8DvuJvR3IIb1ja5g9D3adPcy2CT0RArA9QR3pPGqdUb24h3481dULPXf5Lr1z4bQ77ywlPaKf+7wvRWa7C5BivKqrtDwTu5O9
A0/Mvdn5lb3DJY89KN0fvGxhrbzdMJQ85ooNvptyRD4Ldyq9r3XFvUG4BT7aqBo9GxEivqDDmj0Nche+uYpyPe7T2Dyw4sK9NEZA
PVXY8TtMK5o8hSXrvFDTqLxZ+Bc9+vrzPVSqhz0ODvE8/RjbPNxIqz0F+fc9ZFaNPXqIMj25Rj09fkoKO96DbrxQPVq94vhYPMyO
67zPUTs9MleUvB7um71WkKa8MPxHvIlyHD02IG89EXwEvaePqz2Ktas9cB9FPJpvoD2wnBQ9BCGnvbcYEbwrRuW88kX9vGHFFT0e
10u9MUKEPVjNHj3/nwI9E6nrPP6OgDmj0CK9H++RPKJvrDvUopk78NFUO+tkjTzxqBe5glu5vFa3gjsoeYk99v3/vUAVZL00mty9
8gofPcI87L3vM4U78nwePQuXlLwA0Fs2IGfAPO6vW7tXZeo8Tp75PPsJyD3ykNM8vlO8PWDgBbizvnY9kmy2PQyivbwPZ9M7ZbC1
PP9AhT0RtPk8kh2SPfQNtD08Ope9Tol0PCFJlr0754i9UjSzO8hiz7xOykQ9YSBkPXrwa7xaB8M9b5WnPeljkD2G9Hw9+OX/PHsC
Dj04lEG9442SPW6NjD3BHg0+zNpqPeek0buom4U6syUfvYicFD1MC788AgXCPPpGFD2Eu6G8kFGEPL71pDzzKDK+4G9OvcmyHr6W
a0g9vhuVvQngXj0Di4A8ZC/BvYu9CzyYmRG8durOOpdxmDoi9T29oLbLPcfRWzyeCnQ94o88Pfg4fDyEx1Y9To/oPfTk/zxBNuA9
7QNSvcg9jr13nH69tvGCvfTkrL336Q2+kGHbPEl9yL3/VPG8rKUYPTB7oD0SpfG84ECRvCW3oj1+iuG7mVFfPHfbfD105AM9R48N
PYhhvLwI0O68d7OLvPL9GTuntw69vSCDvDqCFT3KYyu9vom3PcRGkDzoDwQ+/qIcvYXf2L17Ti09WxKzvdDKkLvmv7S9SIeJPSkD
E74DP249LNxxvZ3tfT0gJ/o81x3CPO7OwjzOld09icJ3PJBKB74XgIE7C701vIkKGjzos6k88pVgPGTDbT1oENu9B83EPPkfgjxA
tzk8qNmePN3O/LtYMT86MCMBPV+2Rb1czje9pnGXvNXJ+LyNGYu9Fhe8O8H/dD2gPzq7n/0YvUg0Xb2bJaO84l2kPJipZj2zyrE9
XUn8PZBqGj606VE9gJ1KPaYwwz0d3Ak+XEcMPT60F76htZU7BjDoPWdHBD7oBua94ta1vGR4HDyWi4m7WgduPLz4sbysh4e9FGLc
POSaED1+g9E8bfYWPvSFp73pGSK8su2CvAi1ATwMDYO5qgixPYjgHj37FLA7mo5MvXroK73cx9I8d9WpvQahW7wVQ8Y8S9aJvU9h
ND0eSG89kk3avSDwiL0EXyi9GdABPrHJNrzH4cM9/m+SPc6MmLzzQAK9pSKvPFv4XT0YhTu85npOvdXIn7siOiu9ybFlPTmihD2X
dgQ9FCNpPXblI7yumRA9epkAu1OAGD6AV6C8gphXvdOofL1TclQ9qaDKu6Tz/j3DQd26zedEPOVnI7qgwqc9CvV5PewC3Dsp2N68
uBHIvCHFtTx8Vcy90R+HuzIHDL2yIK29bBBdvV/mVj0VgIs93C5kPef1jDpy9dm97HLMPUDeXr1HIII6+w4CvdcwBL2O/bE9z/qm
PYon17z+Wx894vZTuyNKDL1pGoW8HmiDPYjDET4gXjc9A1msPfhQiTyhHsw9/rOXvaz4JTxdOSE9tsAxvUAGQz39ky67wq2svFA2
Db01zSM9GAnkPRKGjD1Az8e9ouM2vfGSXr3wT2K9xFhFO61Bsr0WQty8EUccvcKlvTxmVq88aRkTva38vLzY3iq9AC8pPfeDgTzX
bUq83u8MPWgIm72y56I8dF0VPbzb372bW849DXOwPQVMnz0oqaO9EO6xu3zlQj3zTY876AeaPY3FOrxKJAW8Hg00vTYQiL0MXZ29
crUmvRk5qT2UgSs91iPrPMDjWT27ewC6++bYPSC5QD2o6gU8p93lvL1Z8z1uawE8tO8VPSgyYz1Gue47dkBUPbuhK70P27M9SsXZ
u9tj17zz4/I82M6mvZarhbqSG4G9m/jBPJ/XWjx1UYY9OBDEven+Ab0aKYa9lHx8O8pHU7wlqbK81Qj7OmbrljtFxVQ83Ko0vUXN
QrypSS89xqYRvUIZZ74882Q9CKJCPc2WeT3ukzu91ExvPTIqaTwMpfO9z6DkvfFhOb4ggd29HMc+PTZsJr5zQJM9F96vvL2oRD3e
5SI9yE6jvUwG3DxJqPS81iTbvLrY+jxspQ496o9KPUTbYDvUMe09rrTtPYYjoT34DkM9KNThPbplET5EXkg+qq3YvchIX7youFI9
2pKNPFc+Zb1p/Qq9EPfRvaT6lTzYX7E8EhjGPTToAD0axo492OwYvXzJfj2PKzK9Y7yzu4dj9Dyk/Bi9eoQEvW44Sj074bc906m6
vK5kTT3yx/o8Fnp5vev4yL2wygW9H+4EvH48/r27deS7JJmFvdzb8b2OW7S9frK3PMeSAbwBOnU9eaQwPMg5gr1r5rG9AnQlPjIG
Bb6mhko9HfmBPR5dirxCqFg9qHkZPC04kj1yyE69sEseOlgkmD2SbV+9l3+KPQp9PL5YNB69L80NPTnaDLwhu6w84avlvF8E97ye
Y4Y9dvcaPPYLMD2Fx/Y7goQGPbDcrryWutG9j8fwvYINnD0EDHO9JPH2PE1T7T1BH3u9U4DyPcSGyD1jFEy9M+ZDPa/MGL2/Pye+
CeeiPdnOEb7Vr6u98IPnOb/6x71ihxi9c6aYvHtVND42+4Q9zuelPFwHkj5IRO49ZbcqO52MTT2bjSu9l1vnvRLJCDsyvTe9MI0E
vvgj5b2hXmU9KHFpPVoBsz3DLjK72BZpvQqjGrwYtA0+XxV0PRaDT700XOw8Rp+wO821Er1CFZU947IUvtAYQ7444xA+qN5OvYtU
sDz9qP08t1+svPwTG71MTWw8NLuDuuSJbT1ZXVO97EKZvG3ut7w2aW47gxE0PEoIAr1Hv+m7xikBvgyJgT3r74k9B4s7vpMCe72/
QKU8sWtbOoFxij1HqDG+GUJ/vhS3BD5c5x4+2tSRPXEeh73QXxO+ClhJvfhS/7x0QYY99gVjOligmbw1IVE8/1UGvYPHYb0Am5K9
JkCxvWh+fDxmVRi9cR5OPYNfKL0Y7/g8kqKFvZ6VJT2vNga8Ag7MvVYeiL3O+1E8hHM5vcq7h70Ei8q8epXVPahgqj08ICi9C6YF
vpZcsryqLgO9bq3MvZTGmr2rlJC9SFUxvKKOeb2MPg6+n6zkPQCNAz3kdQc+ZTtHPU3vCT5m96C7Mmt5PatPJTzhCxc+SaUvuyrC
J7yjtLe6ZjBEvQY5prwaIEY9lGwcvJFvo7z9Ld88DxATvur4kj2cyyq8ijctPXLcAD694YO9nao7vkevyD18kY29/YBTvVXkwL2r
6oe9X3IGvNFgnDy1/oo8htu/vBsDnrt3mew8wkilPX4NaL7J9vI8N+ekvT/oHT71SGm9xBCJPT251T0oGri8lvHyPECEFj42Lwm9
z5tFvTIW6r2Evi693G3pvIhVeL1xsic+A6K4vd+wBr7q7ng9w7UivVskxjuWe1o9fFswvMm9LL3UKj694Gu1vbd+a73dC+i9qJXM
ve4qLz18rB09x3dBOxpKFL1QSOk70MyWPStnCTwurvK899G8PXudNT7f8dU9/reMvVimQjz0I2W9k+bpvJT+7T3HHGM++mu3PBLJ
/D0BBhm+L5qTvbmdzjz24Iw9D7G3vY9aHb2JBqe9M1cKvYLC2LwE1hI++7CgvPjGxDyl8dm9Y8cJvqqiCb4PYzA8SJUjPu5H8juw
OPW8bDIBvjIsGLyNhjQ9LBM6vhiQ8b226ci9bkk4PmlI2r0hNq49j6yTvCfnRr3zwIs84PdGveRKQT3KTom9zI4TPaRoVD05Vcg8
whzcvIP49Lz/bSe9fr1mPisFBT4C75w8X22JvMrvgT3NVQQ9uUqnPVrehzzjHj09eyaDvHNk0zyR2ti91jfJvTsbNT3PgdA9Y8Rd
PZtRorzaMvy9MFlCPTa2XbvsuSe+vAt3PIi0NL3umeq9cdswPrqbAb4MIWy96kJfvFkSLD0+ltI9JaHXPTJGnr3KtIm9g+zlvXT0
uD0IV2e9TrEyPQwkF72ApIQ8nl6DPPt/sbz1tbK7WIoDOmV9rryYGZS8Yw7EveIKm71tMAE+d6VAPWWZEr1jGQ69VkOFPZijU73Z
0RW+b0/5PS3gGT0INmm8s31oPcoac72r6IW8TLeTPXgKwDxPhJs9R932vbWkFz6GUk2+xpM0vsiusjxe6hy+CNI9PFW1Fr7vDkk9
0V3wvLjyqb34zzW8LBryu9vjN732uK+9d/3ruwzJoj29Dhc7z2fCPbm+cT3oV5K+Z2RlvXDNR71HO9+7BgsJvuzhtL3Jdok9b/I1
vrh3ZTxuoYm8yXWiPZ8E7Lwz8/o9nBQwvuvLz7zWKF29u/P5OtT+4rztX7m86zIHPWLuaDxGvKE8uQiEPQRKB72cGRq74jEOvQjA
DDwU2/67hEj+vD/wmzzUv0C8l6RcveweSr22INw8WgWcPZRyGz1mzP+86GNBvtr/3Lx+ABQ+uaQzPvrt7L2jLp89rEoEPgYJWb2s
sx49KxbgvV7bqT0mheW9bt1XvUb/pzwXKV09XqYJvka/uTtlQsO8NJNnPDJsib3O8sC9jZ7NPMnvGz0zFBi+PaQGvlSS+L14Xfc8
LaWvvOA/pL0ncEk9BWYGvCo9n7uWi5w9sYEmvno7jr5Eo5A9vJ/8vXdL2Tw0sre8sE2QPQL3yj0qag++f/8mvOf3vzxF5IK9WKii
Pfwn970iBPY9roPrvEMYOD54jvs6oOF+vZXJXbxDOzE9qfyfPFw0hr09isi8+NVqvVHq6rw6DHK8GSCYPZRsoL37Lmo79iUvvneS
w7scF8Q9cBmevdhksT7lUtg81tk8vIlRE7y2BsC8eoYMvj6o6r0ggj69RlK+PBZaMjzijTo9osIPvoxaGj2RbBW+VMPFPAKC4r1c
Jga9gKsJOxLtGbzANvO9pBKsu9psKbwg7zK9e9QrvSUiHj3sGdy7alaEPabahr1hIyA9WLnBvWJOP7w0aAa+gKCoPGVSIb2+fY+8
L3G9vBOJBb6Z8QC9sRheux9rML0yBZq9PmlROnj8Cb5//om9EOgbvpUrgr1Nzwe9DdxdPQ87O7xipdE9sb9wPXv7YL4UwCU8lAh8
Pfo/Hr4wr7k9YmgYu/VqNLyoWy88/FqWvZF6sz2t8Bu9pD9nvK97nL2IKMo8eUIgvRpiO71PE8297WmSvPCS1b373N68sQU9PUyl
5jwn5xM+JUb7vf652L2aChC9g5uGvZpzub2MKc+9S6dWvVgq8DxOLzK+RT3LvJoiz73TuQi+AYiuOwJQ5LviRu68vXRhvaNtn7yJ
Ntu9rfLru3+5QT3WjFu9cJn1PKAAsrxl6I+9OI0pvai7Gj3Rkic9yFoHPXj40LrGcbG9KpIuvTA6Ej2c1sS9QuRkvdVVuj20QcU8
TjOovcmf3r0u/jG+jP/IvWnCTL3TyzS7bDlnvETInb1ktZW97CTlPQqcjTvz3Ka8vkdWvc/PKT3p3W69MqBxPKsACzyepM48I0KX
vapSQz55BR895sU5OzjdBT1dypq9Vlb5POrwtL07CZy93M4pvOa8zzrEawY98X0zvVWcfDoLAJa8SJE2PdRjXj0O33G8D6JGvB51
a737VgG+KLAzPe6LMz0Sl8C9NLcpPgzwkLxU38S86zWUPL/9przmfBO9KROGvumjrjv1DnY72+J+PHaYRz1RXaw8j4UVPQ8SDj6c
73++UlTkPdVxGD0QEm09hN8Bvv68d73z70m+ZJyzvXArAj16GLw8QX3MPBz5273py3a96kdcPUtRVb2Cneo9e90BvWYmgrwhaeE9
sTu4vWVmwj2IaQ4+JtZjPa5d1TtE+MU98slMPu45GL2pnJ69bEvoPdrhDz4Cddk9fChdvVUn7jzepYq902phvdX68zwFoBU7P8CV
vI6lH70HpF49UGmfvEhwcj2xn1S9yY25vQr3yb0zYkC9wEqevQPni7wXKYW9M0rKPLGPMr2z+nc9HpbKPfogrb39Qr09PFkFPvFJ
T74DNUO95poPPge5tD02dk2+VoGBvRJ5gz1pAWS9sdkLvVT8mD2lH0e9GUdBvSTS0ziPa5O8Gz6dPZL9HrzM0fC9G18OvgYi1r0s
2pk8IvO3vA//YD1Ez7+9yByEvRBW8byo2wu9xL0APR4rXbxssSG973vaPehpH72bqqS7o0TMPbUpD75uwwu+4VjLu4pbg7xl/7i9
qhSdvJraRb3Ka7e9BXHlPIZYfT0cVak8QAUjPccn5b3vSba9lp0mvTyuHLz1NVS8eaa9PPsiBL34hxa9MkIjvcoL47z5FXO8zSr8
u7O3QD0WKrK8p/HvvBD9tz2jIgs+mAtxvbpQpbxRsfY8HAJEvA5fbr2WQgG+1XasvJq6Ur0w01W8yJ2TvbqmGr2zzbG9mhYuvNPk
MT3E1/w9R7ogvUP6w71tnwq8KrqRvZIrpD1k1KO924XDvZ+zCDySarY8nCN3PbNJlbvw0rm9SkKRuyaV4zxLtHA8LggBO78BHL02
TnA9/uFSPS+5n72eXqM9UOUZvfYwM706VwG9ZmRdvVKL9rzhCqS8skIXPOgfp7wMGva8NYNwPTe+B7zwh2e7GTIPPVAErb2EDMe8
D+cTvv69S7w9/Bu82IqDvGl2EL0v+YC++Pv/PdwN2L0nDhC+PtPCvG7QzrxaSsW5ApoWvjgu5ju8Oxs+rMe6vMGkmLw/yFO9azbr
PYBMpr2uqRA8oyYhPGwUL7z/J2M9LqQnPnJhhrxLEJ09RkwKvDfdYz1eui69Cmquve19e7yR/Q6+FIiuu6pPBr7GcAe9sHlqPcjc
4z3+Fvq8YQbXvAI+jD2UPOy81ZC7vMLFDb23wg49zirTPEJkJDyhV+S8KIOdPBchg7saqYS9vKs3PfwIAr3dhsu8KU2rvLUN6rz8
pjq9bgjDPQhgxz0SNgg+BYUIPAt9Ij3yL5a9tu00PfJnib4x33Y8vil3Onu+RL0Wy249rF6UPZAdu73kAg2+YKhVPXDg6LnqDka9
GePSvZmlQLu2PAe+JMssPjWQzD3gPfS8492kvcTDbjziT5m9zjv9vKdkN77kHiy9rpooPdZoFb5/dEO+S5OqOzEEG70q74M9tUsu
PSaPNr3HNHs6LHe/u9rPAT32GRq8hUN0vJtyoj3X2A++lVeGPc2IFb1kvYg9i5vVvfbglD2m2N49nhCJPfysor3IJyM+Xm7ovMZS
YT1Qg0K+V7EPPXJGAr7gHLE975lXvUwDlL3BWJu9LlKHvQzXuD1yCuA9zUFTPJNIZb0Vy/O9BLuAvdMKO73owdS9ZutOvFDIYj3a
jSS7opwhPncUBb7594A71xOuPeQaqD0tn4y9WHnGvYj7hr1cvYA9MJ+dvdNUgLzWEU6+dPN/u13Mxr2MgWk9iyArPHmIAz2s1Sy9
FVs6PO689j1K3iu9hPKBubx8IT2qdiw8TLwQPG0QjjzNG6u8cX8BvUdAkryovVe8G/8+vR2gIDsUnvQ9KKFMvUsHL7vX6wo9C8uy
vZc0fbypVcI8OuUYPerYJb3N32S9MxYGPibLyrnzYEU9RgKFvcxwOj0CB0S92YkOvUZYmDup8oy9+NsQPNyhHD36Z4W8kr6TvbR2
VT1/wdS8MgrvPEGpCb7piNq9FGCkvetKAD33tPW80XzNPaih7z1OCBg+a+rWPEAFSj2mF4+9zKqcPKWqAr6wUx69b0+SvaZHRr1E
fvq8IEgCvi21xTy5bZQ9+KtovFjlybxfJvE7o4g7PRlzLT19X+o9X3VKPdWERLwWeBm+upJ2u1xEBz1R6LQ9gbQ3Pdguab2m7fi9
nhYPPFy8KzzZzi69ThzxvKRtKrzveVe7TPx7urFOorzDRTy9h0FsPDwtwjxgO6k9D5bovDIAK7xUAe678IYHPrAH0LpQkfi9/zrx
vXtDMr3L8ka9cCHfPbYrbT2qtGE7vEKiPGV/aj0CRGe97aT1PAQWiL1DUFY+oc7Bu7GBnr1MA6K7HCM4vZOVozzX+dY8Tmj3vOT1
Dz28IAE9FzHJPNcH4rxTjIW9/wQxPTtyT7zPCw29kUu4PRcGTz0oqOa9emsHvuHJcr2rBpg8LL+wutDo4DyYec696vyBPV2E+Tv4
vsq9omyWumsFXz11gQK+ksLJvQEBjj1gnAG9BX7bPf6Cgz7AhUw9YmxRvf5QPb1qTNe89/ZOPfiAyz0Cj1Y9K0YzPBwCVz3wUd+8
JjmEPV5+Oj1ZN5W9Bw7gPQ4qnb042y68M96zu77Hhb1vKyI82WuNvDest718Zfu9ZMCkvBvrEb6xNCS9LMdJPAvN0D0OJwA8vtjq
vcSo37wVFqA9VJlKvXaEN73yd5U8WfKQvZmftL3OtZG85vnQve3rAr5HNMi9c38APUJzBb469ia+JZDxPKCKd70vuhy9lBrlPOfc
DLyqH3a9gpmYPB7tljvZV3y9FvkvPSLxHD4M2DO8WkIDPTXRmT0HJ3O8cSKvPLVcLL1W5sA9qOsTvCgYjz3MtuM8l+MevUcVyb17
90S+yNIiPtouDb5TyD09O7Ghva6ZHb1rqBM9crjqOn8s9z20DEm9pfcrPFXI/jwU0CQ9hnKUvIhJH72QCpq8+vDLvNf/Br1m35i7
KQ2xPGpB6L0pF+o9wX4HPRkcabwEgJ+7epxFPbWpVL27OJ28uIMwvPrcnLykZBO956G3vEBTfjsPBws9IGzovXnYPb1MNTi+zHUD
voY5TL0+Dgc+yaN2PmuVnj1MT7a9KtkwPjM/dj16iOQ84ZfEPQBVkr3eoq29+nuJPfkR4LxeKfa73q/jPOa5X76ZLT8+DqDwvMJ4
l72Zogw+J2qavWSFXT1OpBs9C+0ovpTd/ryGdqI81v7svDXWYbyVzAK+cAGmvWo9Jr6kw1C9j/CJPahHmzyvg7q9Hyntu0MwK7sE
gxm+10DDPOlNJj2Ua/28PPdyPL/1Bz3vC5+9JXHmPKAWtT1mG989bYjfvDQ/Er22tCu7cpbDvMLP2DglJYM7lcM0PIFbA70fSCW9
1+hjve3Kob3Ihn09SxsLvax8yjyeWFo8+7QRvi7/1b1NNiO9iHYpPi76Hb2VxYI9FfGcPbRaRT44R6G8KFglPjfEGb4fTVm+Lu0f
PS2lHT7j20A9SkfiPcmawD1WgyC+EqdbvSYArrxJpOw9M6wgvqTtg76Yv2G9fikSPmUGlr3YCj+9zoIoPqz4rrqRuRi9XyxgvF5K
oryZU++7iLYGPRhFkjzd8587+s2gvJdizjxBIeQ8KpTdvLGnlj05urm9d92vutoqH74OQ9W90xjnvImEI73oQG6+oGoavTR0uDwG
GUs92/+hvW9hlb1B4vK7S6IKvTmUDzz9rDi+AmA/PRKYez2MF9k84OtIPWFAsrzKoVi9FtUoPYrXRj0E3Ya8vTe4PHF1uT286ma9
5yqmvM9FJ73P+yg+OLEZveDTa72Aqbw9DYEqvTTGOb1pmDK+W4lPPNfHnj3g1GA9Kdu0vU7jybw2+YC8VIsqPHht+L0Cuw28Sjbo
vSEhUL2L6BK9SRTHPcTNIj25tlu9xGX4vLQe8DzKBsm7hHkCPDUYST3LaKU8d56MvdXgMzuqNbK8nA4QPF0HjrwM9vc8aF3JvCKU
Hj3U69E8r+L/vMgZiL0AqsK8xdE2vbB7Vr0FMZU9G8RFvTV4ir1fmLO8NNqDPW5Scr1E0bm9dFofPaBgV70b+ME8g5eQvTNwCL5U
uYi9ylOMuz6Grb2Sobc81fOmPTjMCDlIcbS9zeK9vGANFT1GByo92L1CPe4MCb2YoXk8H1CMvEpnij2aaBW9Xl4svtvnYr29Lge9
Xd7FvWNACL605pG8OdofvY3CKj28ue68qnpjvlh+HL5E09C9OYq2vQ/GFb3wMyG9vIluvXOxsbwUyrW9KyXqvMkoj70BSLG8aqA7
PaQTajsm+rm9lgEmvZTfBbsIfzI9rDaxO4ZfXL2cWEK9xDrEO5AVYD36hEm942E2vfjitr0fhB299S5evVxaB70uMdE9nSktPjzS
Nr3Qf5m9uEMgPA5vv722WJK88hCAvRaKCz1vol+980uXPSiUGL7KjLq9bcIRPkf44r34Di696GYjPgRTy7zDEEq9OS/xvYsQJL1m
6ai9Ki1UvvBz6byee8m9e/nRvRvGQL0bOlK9SXmOvdoYNL4SjEq9ZR0qPAqovr2ZEJC8xpKPvMzO4zwzKR08S8APvQA9A7guwhA9
0eTqPRIXA74cCAe68Lwbvlqz+z1bVMe9QuJFvOHcJr588u87DsYHPTrcrb12eQk+BIRsPTzZqr0Emxu9ZGxcPT8iBj7eQUa8ofQg
vH9BDT1WRX88Jl21vRLXXrxRN7m9+BZXPRHigbzP8to9mJubPdP9uL0p0FW9VYSuvD42dbxSOMK8LPWIPSRwYzoaFoW9/4fnvOnb
rD3FDH68nL02Pcyf+L3vQL89QH66vQqTwro2wYk8PEn/vZIr/LwgFnK9KTQGvvgdAT1SfMq9qSATPdpeVzxv6kM9QBDqO+Z6YrwQ
6wM9glj8vLy1Nj3M/ZO8ZjIJPdLkdT2xxS48+ps0vD32Eb3uoOe7SAUQvcJuvr3AJZW8b8ATvgan4ru4R3e9CbEEPgjoob2qxtM8
aRCzvYhdFz6mLX++/3TevU+nVb11YZY9JFMvvehxmjuGNdG7W5N5vc6ZKT2ttAY8vKNZPRvc8j1qIro8RLSaPZ/yqD2U0wC+3zsp
veQdcr1TTo89zonavQY7gjvqycu8XsP4vVDapL3wPKG9U+2pvb9f6rzJdcw8t9EDPTYMgDylfjU9EksBu8CJHLxuhQW9ot25vUSG
Bb3nsgW90BXVveRIOb2mSyG+imVlvcBs+jvWPa47iACwPOSLfb3JCco8e18LPaGwDD6FQas7tj1kPdRSV72S8mi99Ab6PAWRMz1D
JJG7oYipPMYiyzzYEI48mEtbPjjw0L1JEGm9ZO0BPMKbqTz6fRA9OsmEPPVSXb2qBMK9eHFZvZg7tzyjuje9zzcQvZsvuTxhmyg9
hAHCvBjD4jzdNTK98ANrvuKbVL2wuwq+OhLvPO/lCDub1eK9cLWtvBxhzL1K6189y9mVvPsn9L1QHhO+060EPUyteDwWoQ29LYRe
Pctnu7xQXxe98grSveAoUbwJ29u9wGCgO4PY+b37FRm+ZGA8vSw2Ej1zmuO8SdygvH6Esb3At0e9Cy82vURP0L1y2qu9au4hvfLD
X7ul0oa9QG6pPa3qBr2BYbw9AOCGvP2hCL0vt/O93q8JvUdT3j3Ebl6+3vnjPGajnrykKQg8ZIWLPbL/Jr65DuA8KGEXPHo5BD4s
K+W9vwuEu+pNj73Tqa+86V0DvUPngL2UhmE9rtzlvV0CvzxT7Su98t2jveFi6rzd412+XE8WveT92D1G+si9pJvLvXz1rj0UiPy9
oMGIvUCn8bzm5pu6Z58jPTDHm704smO8LKapumgi1r1FyIq96qEdPcmjC70nCey8URc2vTzTbb0euR09cI3pu/gXi7xyvTa910oL
PjRrLj6Xx3C+WWsvvghkMj1PaEy9tqtRvcFOi7xwKk69yGDUuehX2jzM8ry9I4Tvu2DTPL6zNbU8mt2UvQ4vdr0b5oe8mCVFvWKv
jT3MEB0+5yPPvWIi0r3IuPc9iBcfPo8XtTvtcou9aJHiPZHnz73qBT6+kMskuawcCr3LzBK8Re7QPMyMwj0KJKu9juNQvVl/xLwS
/r28AjIUvUaygzqKHYq95G4dPOy3Pz0jSwW9M2cjvr9ANjxAI1m9+KeSONoWmD29FkW+1tp1OoBVIr1uYCM9L9nOPYiCgjzIZSK9
+kluvB1X4z2Ccw09rWquvGQKED6Ll0c+LTggvNQfjL2QRFc91aSSvWYYSL78ez+9lSvdvfDG2L2y9sK99ID+vLpxtL1a2Lk9yZYT
vXXyzjzoo2E7NUAnvk9w3L067+o8VRvFvQ0lDD0WCR0+Em3avXviUTwheV498V0qPX1cDb5FCgk9+mxzvU5PQrw7kR696p0mPHBd
Zb5T9ne+ZEApvv74n71TXLk9hfBGO+D3Arygn8K8DFkmvUIfRL0COxa8suIWvbam9DvMo/e8vESXPABA87vBejs9YhLYvPa6A72l
DTK90ZXivWLzljwpbYA90J2wvF9nFj3rL/+9Liy/Pesn/jwEM9w99xRvvYiKJb2UP2e+nmgJPCVhMr2fihg+YqCIveSP/71dXRI9
BqIoPpRd6LvN1/g8euUevVczrrxBnxq9xsTpPPx/Eb4aj789Tet1vFNVjL3ShFy9YBE/vTyGXD3GEey9VUXsu0buB75v8S++5MH9
ve8aw712oKq9xEY9vSZpqj3kGQo9AhiGvZAadj1iANK8uuf7PITQE76cIei9Tl1sPFB/Pjwit5u9jrGMvOr4FL1WBT6+ZIklPbOE
qz2l4xu+UJi6OwQuIz0di0s9cF6DvXdEe7068Ya8gNSyvIXCAD3crcI8AbEBviw1uj2sTRM+n0uJPPDx2r3QqF+6l/fOvYFODD4o
6dM8LdeZvC7KOD32PDc7Xs/BPWSApL1kI7G9pO7ovZB0br197329
"""),
    'res4.1.b': ((32,), """
+o1bPNrGoj0EajI9NtwUPfTMcD0gOiO9Hf2rvH2AzrxYiFS97R7pO8GQDT1m1yC9ioPAvPBBVD14iZI9vuDavD3hJDzi0BW92TxZ
vQjBJLxqryw7aWevvXX5BL20kmK98V0RO5N5bTxkcKK9UFljvQAXLT1+q3a8SxbVvIunB70=
"""),
    'actor0.w': ((128, 167), """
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
mIKivFv9i7xOLq+9oC+1vMk1qb2q2pW9BvQdvbljlL1DDpa73gZrvb7GKT3wqKK98Keavb13kr1ls/c8R+NTveGTPDwc96i9wOCI
vWMQh73oBHS9olevvctKZLzo1Ig82Bmuve2TEb3LH8s81r+evRty3LwGRc27Pdinu9Ad6Tuf6IS7P/Z3PZtRrDwW/hE97OaQvZNq
mr3Vx428zZpEPY377DsZXCu9vrlTu+NpEL2/YvY8zM4VPcn9gbyeVqS886AXvcfmZz31x4m8+ss/vV/xvzw1Pgc99JzOPHLX87xN
hE49jlGkvTDhNT3RlIM9/keePQaGPL1+vHm9NjCivfCLFzvtdyQ9est5PP+/BDtQ3Fg9LObFPJfnzb3P5mI8wIrZO0bHZj1s7Ii8
hfqOvTox1j1yW2A9siNEPb2QwztwODS+abo5PATXqz2knOk8RsmHPYN2ab2zmhs9kDYPvWrhRb34MvG8Mo8tvqdakLxkvSA9dhXt
vTaNmj2qFf49DZptvUzhaT2DmgI93Vt0va6g3D0j9cG8ggMQvrohNr5z6Nq9R/wWvHBFnbyYbfS9zHNBvQFVH7z7Dv89NwcQPU4m
L71m1fU8t1XbvcxQNr1RWm8921gSPK8yyD1pcDE+kqubui8z1LyeFlq9vjKVuhLruT24Y9W9qKA/PissCbyd5Y09rrQhvAVUPTye
Orm9fnDLPfcf7Dx0heo9X7hXOk6YlzvRlGS9UkrKvarXHLw6rGA9E5LWvEj/tDwT/Je9DiXXvT6MeLz115K8mB70vExusLx4ypa9
bZkZPZ1c1j0wcCk9//DdvJtpkL0V75E9xxNNux8LUD0aQtY8Jbr3PcXGcD1XAFY979xOvaEbYrxkb9o9IJeXPMx8V70bdyI8SzzY
vHomNryDijc9mDNWPUADNj3Ldgq+YE/1vON0MT1K7zw91J4SvLuLMD3ppK29e/2zPHTpQjz5bDu93MmWPbGjqjw42IG95o4LPB6R
+LxrQQI9MoSnvUt5273Cwyw7ahDtvYb9BzzYLWA9E39mvfZ36DxQXze8RAczPv/wLb7PY8Q86i4YvriAi7yrYAs+tk86PqBBIj7G
7c49X8yFPZZuMr6YQcy7kdQpvtO0+D0UaVc9rJ9eOvieiL0Ii6Q839yiPANbO72YjGy9YhSFPqViC74eEcE9OCm/uzbC+rwsEWY7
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
up7FvA==
"""),
    'actor0.b': ((128,), """
0amcvYoYnb2sLCO9dsxtPWs5Zr10d9Q8TQRFvQitl73+jFS9X/CjvBXOTLzgbYw9Fh9jPa8PvD1lR7y9LisuvWr7Dz1YbKY8fIa3
vNVMoT01y+M8h+/FvDREcL0+QZs7l0OAPR2myDi5YUy9iXtqPWMFrD1SOBq9aqOjvW41KD2IqTY98rbuvWbfnb36DMm8pmlJPaAY
KTtFRoK8E/QWvbcNM7xuO4+80rFQvebXk7009no8OHshPZXikDzhGN090AUQvZLRrzySbIM8qKBTPfLw0jonLK68H0LgPIUg/Lzj
Pkq9vbLhPLB0mz2bQzQ7tPHIPH11SD3hz6c9VcDAvcbY+LxpIoU9JH+hvaPsH72F5ag8UgwTPes3nD3SFvy8/fGfPSfsOz2BvHY9
/oyXPK/fjjwWDYa9DdR4vc6/dj1yNaS7PrAPveMbYL0DQ1I9tnSWvVphgD1GdTY8KJYOPWC2SjwrpJw9kkRDvcKZTT33Nra9QTpe
vfZz/LxBlcK9TbOcPY1iPb08syM97mOCPdfs0D1iplG9rPBYPW6pu7z0YVM9o3ZkvU5ejb1Ce4Q99il3OpjnvLzbs4o97f3JPA1C
Yb3cLoy9faFdvfxWoD21fI48XpAevYFGnryGTF693jsjvRx5sLxAyiY9Ww5RPUaAgb3bEqq97cToPFlVPz0=
"""),
    'actor1.w': ((64, 128), """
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
Wv5SvQfV67tTOic9y+CnPC92ND3jAae9oBgbvS7yBT138Vc9aDTkOy31a7yAJ4g9UvO8ui0N3bsuJJY9LtuwvS3YvLyMtRI8xp15
PS+3or3hgc08oUpUvWf9v72/RK+9u0C9O1KZ2rvcP8m9qmKGvaeCrrx+9ti8MqqBO0bclb1GdAM9w+h5PS74Jj1csM+84YLhOkSx
v72tQ5A91r+OveMpmbw4mgq9ftWXPTOoGLwHRwG7S/hqPdrUu73bLqe9S8JEPRIUQj2LFAk98o1uvb5UxztwDrO9tl2CPTvmYb14
cxM9xESWPZ6kt71meW+91iw8vSlD+7zIsog8NSMCPD64LzwqqAs9Anl+PbfZPb0gVrY6Z/tMPX4Daz2XSIu4N7SDvSw5iT3PO4A7
AELluhy+Jj1lXF29TkWWvFDCuLy80fQ8+4UMvBrdVb0j4Vk816cpPX4MkDz3Ijw90e2QPPLBJr05ZCQ7BpV+vczw/rzFNzQ94JcP
PSKZ1Ly6Auq8Im4nPAW2wbwPjB+9vo01vTeWqD5J5+K70jsNvi5R8z3SQ+o9WGSUveiOWb3NxWM9DBsOPllOgb1TKm28fqXSvVJs
Vj16WQe9EzWhvXZWPb029x69MCFBvDp+szvRbFi+vHUSvgZklT0d5CA9/PDfPTURYD3Dpz+9mtUVu/XESz3G/NA9Hg0dPvAjDD5Q
lu+9PtGau77lhz7xD8Q8oFOfPTB7lT21zr29OSKAPYyMgz0Xk9W9dlvxPcwyAr6oLS297AKxPceUJD6eMZO97kLbu/gRDDx9GAi9
AaiRPYDYgj28/AY+Tl0IPmnGpT1a8ew9k3UhPXICAj5/3rw9ImxBviZkETvo0UM+prvLvYDopL0VcBe+QDWuvaa1jD6EGzm9jxxT
PXaPJD6W7oA9qvWQPZzYe71YX0o7SgwLPkxvoj2jcAM+OXaCPLK0Or44F7o9wEfJvFU0a72tNQY9bLimuojnGz5lOg083JKCvVwB
cDz3ohq+NDkFPlaYlL1MxX+8P1zRu2Rwjz3X+O67ifiFvqavkz6kbg0+Mn3mvU/64D0VPpy84yMkvaahBb2j1Ji+2hkkvgW6bz0P
04u+t92Eve2CDr7+Ngu+tFQ1vSm4qT1CtIc9ecKfvToVuzwTzV2+E+cCPfOxh7xx9sC6Gkc7PadHJ73uIX+9+Fj9PIVwAz1yJ7Y8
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
"""),
    'actor1.b': ((64,), """
KF6JPUzS6rymHNy8CnrhvfA9bTxUK/s8qslyvfqpxzw4guE8UKf9vZwIJj4PtIi9nluJvZgfQjvyN6i8QiZdvToMjz22qdu9NK02
ve/T0T2CeYE8YLMNPW5lm71vnig9Q/KVPZF9Db2w+hk+FkItvUIRl7xmBK89HFFiPfmdqL1Oppm9hvyAvTbCj71U6Sc9ev7fPagi
FD10Eys9Un0NvdbU1j26xwA9KeiWvAaabbxTQmm9pLRYvU5DFj4EzyQ+fruVvH7Yu73KvFI9ZK71vTIwDT0yID89REKtPVm1hz17
BJ89oNbDPKPTDzuwp2k9iqeXvUYbxz3zEIu8jAMSvQ==
"""),
    'actor2.w': ((1, 64), """
1jnVPvXjY76me4u+/Fy7Ptw7br7Bbq6+SBdbvsOKpz7v4oW+QlsJP90tvT4Eq4C+pth7vXGrmL5aBR08fDSGvrTPmj6VhM67/anz
vvi/kD5lEVu+aBldPvtpxT6tgpg+gDSSPrJPlb4flnI+ISfgPPJzgD6e9Gq+PKePPhg3YT3J2qY+1Bv2PmJ3lj4KMny+EoeDPuLH
jL7rF7I+RBnYPvRaqr4B2aY+WDh5PWYkiL6PhpW7jCWyPdX/dj5e4pY+A7LBPsGRGr0f9XW+tajTPK1jsL5tz5s+GpuFPqRfQD6c
rME+1vqWvpJijb60TYC+8Gq9PjH3jT67cxM8jDJQvQ==
"""),
    'actor2.b': ((1,), """
k1lVvw==
"""),
}
