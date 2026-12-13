ALL PROJECT RULES ::: 0 == BLACK
                      1 == WHITE

            ALWAYS



Engine. making it make some sense!

pipeline structure basic:
- read sgf files
-turn them into a structure, game, game has winner, moves etc. (check and test sizes etc)

-use Board to play the game, if there is not winner in given structure, find it at the end of the game.

-For each position in the game, create the BasicPosition, giving the cells, the winner, and the last 10 moves, and ko

-BasicPosition gets passed to MakeFeaturePlanes and there is it calculated all the planes needed, such as liberties, moves, maybe ladders etc, and gets all converted into a FeaturedPosition Object ()

-FeaturedPosition goes to encoder where all the nd arrays get converted into a bitmask if i rememer its 1106 bytes in total

-make shards of like 3k games. 

-decoder takes a shard, and decodes all of it into the full feature tensors

-batcher yeals batches

-goes to network:w

