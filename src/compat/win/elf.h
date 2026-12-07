#pragma once
// [win] ELF types for card_probe.cu's kernel preload (LAZY module loading only): on Windows the library is a PE file,
// the ELF magic check fails and the preload reports "not available" (-2)
#include "qe_win_compat.h"
#define EI_NIDENT 16
#define EI_CLASS 4
#define ELFCLASS64 2
#define ELFMAG "\177ELF"
#define SELFMAG 4
#define SHT_SYMTAB 2
#define SHT_DYNSYM 11
#define STT_FUNC 2
#define SHN_UNDEF 0
#define ELF64_ST_TYPE(i) ((i) & 0xf)
typedef struct {
    unsigned char e_ident[EI_NIDENT];
    uint16_t e_type, e_machine;
    uint32_t e_version;
    uint64_t e_entry, e_phoff, e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
} Elf64_Ehdr;
typedef struct {
    uint32_t sh_name, sh_type;
    uint64_t sh_flags, sh_addr, sh_offset, sh_size;
    uint32_t sh_link, sh_info;
    uint64_t sh_addralign, sh_entsize;
} Elf64_Shdr;
typedef struct {
    uint32_t st_name;
    unsigned char st_info, st_other;
    uint16_t st_shndx;
    uint64_t st_value, st_size;
} Elf64_Sym;
typedef struct { uint32_t n_namesz, n_descsz, n_type; } Elf64_Nhdr;
