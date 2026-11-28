# LUTOS kernel firmware build (bare-metal RISC-V, links against LiteX libbase).
# Adapted from litex_bare_metal_demo's Makefile.
#
#   make BUILD_DIR=../../build/sim        # build lutos.bin
#
# BUILD_DIR must point at the LUTX SoC build (build/sim) for the generated
# headers, libs, crt0 and linker regions.

BUILD_DIR ?= ../../build/sim
KERNEL_DIR := $(abspath ..)

include $(BUILD_DIR)/software/include/generated/variables.mak
include $(SOC_DIRECTORY)/software/common.mak

OBJECTS = crt0.o kmain.o lutx.o lutx_train.o model.o trace.o accel.o proc.o \
          syscall.o arch.o trap.o

CFLAGS += -I$(KERNEL_DIR) -I$(KERNEL_DIR)/model

COMMA = ,
REGULAR_LIBS = $(filter-out $(ALWAYS_LINK_LIBS),$(LIBS))
ALWAYS_LINK_LIBFLAGS = $(if $(ALWAYS_LINK_LIBS),-Wl$(COMMA)--whole-archive $(ALWAYS_LINK_LIBS:lib%=-l%) -Wl$(COMMA)--no-whole-archive)

all: lutos.bin

%.bin: %.elf
	$(OBJCOPY) -O binary $< $@
ifneq ($(OS),Windows_NT)
	chmod -x $@
endif

lutos.elf: $(OBJECTS)
	$(CC) $(LDFLAGS) -T linker.ld -N -o $@ \
		$(OBJECTS) \
		$(PACKAGES:%=-L$(BUILD_DIR)/software/%) \
		-Wl,--start-group \
		$(REGULAR_LIBS:lib%=-l%) \
		$(ALWAYS_LINK_LIBFLAGS) \
		-Wl,--end-group \
		-Wl,--gc-sections \
		-Wl,-Map,$@.map
ifneq ($(OS),Windows_NT)
	chmod -x $@
endif

-include $(OBJECTS:.o=.d)

VPATH = $(KERNEL_DIR):$(KERNEL_DIR)/drivers:$(KERNEL_DIR)/model:$(KERNEL_DIR)/trace:$(KERNEL_DIR)/accel:$(KERNEL_DIR)/proc:$(KERNEL_DIR)/sys:$(KERNEL_DIR)/arch:$(CPU_DIRECTORY):$(BIOS_DIRECTORY)

%.o: %.c
	$(compile)

%.o: %.S
	$(assemble)

clean:
	$(RM) $(OBJECTS) lutos.elf lutos.bin *.d .*~ *~

.PHONY: all clean
