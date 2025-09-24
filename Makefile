CC = gcc
CFLAGS = -ansi -Wall -Wextra -Werror -pedantic-errors
LDFLAGS = -lm

TARGET = symnmf
OBJS = symnmf.o symnmf_utils.o

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $(TARGET) $(OBJS) $(LDFLAGS)

symnmf.o: symnmf.c symnmf.h symnmf_utils.h
	$(CC) $(CFLAGS) -c symnmf.c

symnmf_utils.o: symnmf_utils.c symnmf_utils.h
	$(CC) $(CFLAGS) -c symnmf_utils.c

clean:
	rm -f $(TARGET) $(OBJS)
