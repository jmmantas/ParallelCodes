#Makefile

# CUDA code generation flags

OBJ = advection1d
SRC=$(OBJ).cu

PYTHON_INCLUDE_DIR  := $(shell python3 -c "import sysconfig; print(sysconfig.get_path('include'))")
NUMPY_INCLUDE_DIR   := $(shell python3 -c "import numpy; print(numpy.get_include())")
PYTHON_LIB_DIR      := $(shell python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")	

PYTHON_LINK_FLAGS1       :=-L$(PYTHON_LIB_DIR) -lpython3   -lm



PYTHON_LINK_FLAGS2       :=$(shell python3-config --includes --ldflags --embed)


${OBJ}:${SRC}
	nvcc -I$(NUMPY_INCLUDE_DIR) -I$(PYTHON_INCLUDE_DIR)   -O3 -m64 -std=c++11 -Wno-deprecated-gpu-targets -Wno-deprecated-declarations -diag-suppress 550 $(PYTHON_LINK_FLAGS2)   ${SRC} -o ${OBJ}

clean: 
	rm ${OBJ} *.o *~ ${OBJ}.pdf
      