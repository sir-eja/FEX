/*
$info$
tags: thunklibs|Vulkan
$end_info$
*/

#define VK_USE_64_BIT_PTR_DEFINES 0

#define VK_USE_PLATFORM_XLIB_XRANDR_EXT
#define VK_USE_PLATFORM_XLIB_KHR
#define VK_USE_PLATFORM_XCB_KHR
#define VK_USE_PLATFORM_WAYLAND_KHR
#include <vulkan/vulkan.h>

#include "common/Host.h"

#include <cassert>
#include <cstring>
#include <mutex>
#include <span>
#include <string_view>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef IS_32BIT_THUNK
// Union type embedded in VkDescriptorGetInfoEXT
template<>
struct guest_layout<VkDescriptorDataEXT> {
  char union_storage[8];
};
#endif

#ifdef IS_32BIT_THUNK
#include <atomic>

// Dispatchable handles point at host objects, so the 32-bit guest gets an index into this table instead
template<>
inline constexpr bool is_translated_host_object<VkInstance_T> = true;
template<>
inline constexpr bool is_translated_host_object<VkPhysicalDevice_T> = true;
template<>
inline constexpr bool is_translated_host_object<VkDevice_T> = true;
template<>
inline constexpr bool is_translated_host_object<VkQueue_T> = true;
template<>
inline constexpr bool is_translated_host_object<VkCommandBuffer_T> = true;
template<>
inline constexpr bool is_translated_host_object<VkExternalComputeQueueNV_T> = true;

static constexpr uint32_t MaxHostObjects = 1 << 20;
static std::atomic<void*> HostObjects[MaxHostObjects];
static std::mutex HostObjectsMutex;
static std::unordered_map<void*, uint32_t> GuestHandles;
static std::vector<uint32_t> FreeHostObjectSlots;
static uint32_t UsedHostObjectSlots;

uint32_t HostObjectToGuest(void* host) {
  if (!host) {
    return 0;
  }
  std::lock_guard lk {HostObjectsMutex};
  auto [it, added] = GuestHandles.try_emplace(host, 0);
  if (added) {
    if (!FreeHostObjectSlots.empty()) {
      it->second = FreeHostObjectSlots.back();
      FreeHostObjectSlots.pop_back();
    } else if (UsedHostObjectSlots < MaxHostObjects) {
      it->second = UsedHostObjectSlots++;
    } else {
      fprintf(stderr, "ERROR: Too many Vulkan dispatchable objects for a 32-bit guest\n");
      std::abort();
    }
    HostObjects[it->second].store(host, std::memory_order_release);
  }
  return (it->second + 1) * 16;
}

static void ForgetHostObject(void* host) {
  std::lock_guard lk {HostObjectsMutex};
  if (auto it = GuestHandles.find(host); it != GuestHandles.end()) {
    HostObjects[it->second].store(nullptr, std::memory_order_release);
    FreeHostObjectSlots.push_back(it->second);
    GuestHandles.erase(it);
  }
}

void* GuestToHostObject(uint32_t guest) {
  if (!guest) {
    return nullptr;
  }
  const uint32_t index = guest / 16 - 1;
  if (guest % 16 || index >= MaxHostObjects) {
    fprintf(stderr, "ERROR: Invalid Vulkan handle %#x from a 32-bit guest\n", guest);
    std::abort();
  }
  return HostObjects[index].load(std::memory_order_acquire);
}

// Debug names and private data identify dispatchable objects by the handle the guest got
static uint64_t HostObjectHandle32(VkObjectType type, uint64_t handle) {
  switch (type) {
  case VK_OBJECT_TYPE_INSTANCE:
  case VK_OBJECT_TYPE_PHYSICAL_DEVICE:
  case VK_OBJECT_TYPE_DEVICE:
  case VK_OBJECT_TYPE_QUEUE:
  case VK_OBJECT_TYPE_COMMAND_BUFFER:
  case VK_OBJECT_TYPE_EXTERNAL_COMPUTE_QUEUE_NV:
    return reinterpret_cast<uintptr_t>(GuestToHostObject(static_cast<uint32_t>(handle)));
  default:
    return handle;
  }
}
#endif

#include "thunkgen_host_libvulkan.inl"

#include <common/X11Manager.h>

static bool SetupInstance {};
static std::mutex SetupMutex {};

#define LDR_PTR(fn) fexldr_ptr_libvulkan_##fn

static void DoSetupWithInstance(VkInstance instance) {
  std::unique_lock lk {SetupMutex};

  // Needed since the Guest-endpoint calls without a function pointer
  // TODO: Support use of multiple instances
  (void*&)LDR_PTR(vkGetDeviceProcAddr) = (void*)LDR_PTR(vkGetInstanceProcAddr)(instance, "vkGetDeviceProcAddr");
  if (LDR_PTR(vkGetDeviceProcAddr) == nullptr) {
    std::abort();
  }

  // Query pointers for non-EXT functions customized below
  (void*&)LDR_PTR(vkCreateDevice) = (void*)LDR_PTR(vkGetInstanceProcAddr)(instance, "vkCreateDevice");

  // Only do this lookup once.
  // NOTE: If vkGetInstanceProcAddr was called with a null instance, only a few function pointers will be filled with non-null values, so we do repeat the lookup in that case
  if (instance) {
    SetupInstance = true;
  }
}

#ifdef IS_32BIT_THUNK
static VkResult CreateDevice32(VkPhysicalDevice physical_device, const VkDeviceCreateInfo* info, VkDevice* out);
static VkResult AllocateMemory32(PFN_vkAllocateMemory allocate, VkDevice device, const VkMemoryAllocateInfo* info,
                                 VkDeviceMemory* memory);
static void FreeMemory32(PFN_vkFreeMemory free_memory, VkDevice device, VkDeviceMemory memory);
static VkResult MapMemory32(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                            guest_layout<void**> data);
static void TrackCommandBuffers32(VkDevice device, VkCommandPool pool, std::span<const VkCommandBuffer> buffers);
static void ForgetCommandBuffers32(VkDevice device, VkCommandPool pool, std::span<const VkCommandBuffer> buffers);
template<typename Fn>
static void RememberOnce(Fn*& slot, PFN_vkVoidFunction fn);
#endif

#define FEXFN_IMPL(fn) fexfn_impl_libvulkan_##fn

static X11Manager x11_manager;

static void fexfn_impl_libvulkan_Vulkan_SetGuestXGetVisualInfo(uintptr_t GuestTarget, uintptr_t GuestUnpacker) {
  MakeHostTrampolineForGuestFunctionAt(GuestTarget, GuestUnpacker, &x11_manager.GuestXGetVisualInfo);
}

static void fexfn_impl_libvulkan_Vulkan_SetGuestXSync(uintptr_t GuestTarget, uintptr_t GuestUnpacker) {
  MakeHostTrampolineForGuestFunctionAt(GuestTarget, GuestUnpacker, &x11_manager.GuestXSync);
}

static void fexfn_impl_libvulkan_Vulkan_SetGuestXDisplayString(uintptr_t GuestTarget, uintptr_t GuestUnpacker) {
  MakeHostTrampolineForGuestFunctionAt(GuestTarget, GuestUnpacker, &x11_manager.GuestXDisplayString);
}

void fex_custom_repack_entry(host_layout<VkXcbSurfaceCreateInfoKHR>& to, const guest_layout<VkXcbSurfaceCreateInfoKHR>& from) {
  // TODO: xcb_aux_sync?
  to.data.connection = x11_manager.GuestToHostConnection(const_cast<xcb_connection_t*>(from.data.connection.force_get_host_pointer()));
}

bool fex_custom_repack_exit(guest_layout<VkXcbSurfaceCreateInfoKHR>&, const host_layout<VkXcbSurfaceCreateInfoKHR>&) {
  // TODO: xcb_sync?
  return true;
}

void fex_custom_repack_entry(host_layout<VkXlibSurfaceCreateInfoKHR>& to, const guest_layout<VkXlibSurfaceCreateInfoKHR>& from) {
  to.data.dpy = x11_manager.GuestToHostDisplay(const_cast<Display*>(from.data.dpy.force_get_host_pointer()));
}

bool fex_custom_repack_exit(guest_layout<VkXlibSurfaceCreateInfoKHR>&, const host_layout<VkXlibSurfaceCreateInfoKHR>& from) {
  x11_manager.HostXFlush(from.data.dpy);
  return true;
}

static VkResult fexfn_impl_libvulkan_vkAcquireXlibDisplayEXT(VkPhysicalDevice a_0, guest_layout<Display*> a_1, VkDisplayKHR a_2) {
  auto host_display = x11_manager.GuestToHostDisplay(a_1.force_get_host_pointer());
  auto ret = fexldr_ptr_libvulkan_vkAcquireXlibDisplayEXT(a_0, host_display, a_2);
  x11_manager.HostXFlush(host_display);
  return ret;
}

static VkResult fexfn_impl_libvulkan_vkGetRandROutputDisplayEXT(VkPhysicalDevice a_0, guest_layout<Display*> a_1, RROutput a_2, VkDisplayKHR* a_3) {
  auto host_display = x11_manager.GuestToHostDisplay(a_1.force_get_host_pointer());
  auto ret = fexldr_ptr_libvulkan_vkGetRandROutputDisplayEXT(a_0, host_display, a_2, a_3);
  x11_manager.HostXFlush(host_display);
  return ret;
}

static VkBool32 fexfn_impl_libvulkan_vkGetPhysicalDeviceXcbPresentationSupportKHR(VkPhysicalDevice a_0, uint32_t a_1,
                                                                                  guest_layout<xcb_connection_t*> a_2, xcb_visualid_t a_3) {
  auto host_connection = x11_manager.GuestToHostConnection(a_2.force_get_host_pointer());
  return fexldr_ptr_libvulkan_vkGetPhysicalDeviceXcbPresentationSupportKHR(a_0, a_1, host_connection, a_3);
}

static VkBool32 fexfn_impl_libvulkan_vkGetPhysicalDeviceXlibPresentationSupportKHR(VkPhysicalDevice a_0, uint32_t a_1,
                                                                                   guest_layout<Display*> a_2, VisualID a_3) {
  auto host_display = x11_manager.GuestToHostDisplay(a_2.force_get_host_pointer());
  auto ret = fexldr_ptr_libvulkan_vkGetPhysicalDeviceXlibPresentationSupportKHR(a_0, a_1, host_display, a_3);
  x11_manager.HostXFlush(host_display);
  return ret;
}

// Functions with callbacks are overridden to ignore the guest-side callbacks

static VkResult
FEXFN_IMPL(vkCreateShaderModule)(VkDevice a_0, const VkShaderModuleCreateInfo* a_1, const VkAllocationCallbacks* a_2, VkShaderModule* a_3) {
  auto fn = reinterpret_cast<PFN_vkCreateShaderModule>(LDR_PTR(vkGetDeviceProcAddr)(a_0, "vkCreateShaderModule"));
  return fn(a_0, a_1, nullptr, a_3);
}

static VkBool32
DummyVkDebugReportCallback(VkDebugReportFlagsEXT, VkDebugReportObjectTypeEXT, uint64_t, size_t, int32_t, const char*, const char*, void*) {
  return VK_FALSE;
}

static VkResult FEXFN_IMPL(vkCreateInstance)(const VkInstanceCreateInfo* a_0, const VkAllocationCallbacks* a_1, guest_layout<VkInstance*> a_2) {
  const VkInstanceCreateInfo* vk_struct_base = a_0;
  for (const VkBaseInStructure* vk_struct = reinterpret_cast<const VkBaseInStructure*>(vk_struct_base); vk_struct->pNext;
       vk_struct = vk_struct->pNext) {
    // Override guest callbacks used for VK_EXT_debug_report
    if (reinterpret_cast<const VkBaseInStructure*>(vk_struct->pNext)->sType == VK_STRUCTURE_TYPE_DEBUG_REPORT_CREATE_INFO_EXT) {
      // Overwrite the pNext pointer, ignoring its const-qualifier
#ifdef IS_32BIT_THUNK
      auto removed = vk_struct->pNext;
      const_cast<VkBaseInStructure*>(vk_struct)->pNext = removed->pNext;
      free(const_cast<VkBaseInStructure*>(removed));
#else
      const_cast<VkBaseInStructure*>(vk_struct)->pNext = vk_struct->pNext->pNext;
#endif

      // If we copied over a nullptr for pNext then early exit
      if (!vk_struct->pNext) {
        break;
      }
    }
  }

  VkInstance out;
  auto ret = LDR_PTR(vkCreateInstance)(vk_struct_base, nullptr, &out);
  *a_2.get_pointer() = to_guest(to_host_layout(out));
  return ret;
}

static VkResult FEXFN_IMPL(vkCreateDevice)(VkPhysicalDevice a_0, const VkDeviceCreateInfo* a_1, const VkAllocationCallbacks* a_2,
                                           guest_layout<VkDevice*> a_3) {
  VkDevice out;
#ifdef IS_32BIT_THUNK
  auto ret = CreateDevice32(a_0, a_1, &out);
  if (ret != VK_SUCCESS) {
    return ret;
  }
#else
  auto ret = LDR_PTR(vkCreateDevice)(a_0, a_1, nullptr, &out);
#endif
  *a_3.get_pointer() = to_guest(to_host_layout(out));

  // Reload device-specific function pointers used in custom implementations.
  // This is only done in advance for functions that don't take a VkDevice
  // argument. Since this breaks multi-device scenarios, other functions reload
  // the function pointer on-demand.
  // NOTE: Running KHR-GLES31.core.compute_shader.simple-compute-shared_context with zink may trigger related issues
  // TODO: Support multi-device scenarios everywhere
#ifdef IS_32BIT_THUNK
  RememberOnce(LDR_PTR(vkCmdSetVertexInputEXT), LDR_PTR(vkGetDeviceProcAddr)(out, "vkCmdSetVertexInputEXT"));
  RememberOnce(LDR_PTR(vkQueueSubmit), LDR_PTR(vkGetDeviceProcAddr)(out, "vkQueueSubmit"));
#else
  // No functions affected on 64-bit
#endif

  return ret;
}

static VkResult FEXFN_IMPL(vkAllocateMemory)(VkDevice a_0, const VkMemoryAllocateInfo* a_1, const VkAllocationCallbacks* a_2, VkDeviceMemory* a_3) {
  auto fn = reinterpret_cast<PFN_vkAllocateMemory>(LDR_PTR(vkGetDeviceProcAddr)(a_0, "vkAllocateMemory"));
#ifdef IS_32BIT_THUNK
  return AllocateMemory32(fn, a_0, a_1, a_3);
#else
  return fn(a_0, a_1, nullptr, a_3);
#endif
}

static void FEXFN_IMPL(vkFreeMemory)(VkDevice a_0, VkDeviceMemory a_1, const VkAllocationCallbacks* a_2) {
  auto fn = reinterpret_cast<PFN_vkFreeMemory>(LDR_PTR(vkGetDeviceProcAddr)(a_0, "vkFreeMemory"));
#ifdef IS_32BIT_THUNK
  FreeMemory32(fn, a_0, a_1);
#else
  fn(a_0, a_1, nullptr);
#endif
}

static VkResult FEXFN_IMPL(vkCreateDebugReportCallbackEXT)(VkInstance a_0, guest_layout<const VkDebugReportCallbackCreateInfoEXT*> a_1,
                                                           const VkAllocationCallbacks* a_2, VkDebugReportCallbackEXT* a_3) {
  auto overridden_callback = host_layout<VkDebugReportCallbackCreateInfoEXT> {*a_1.get_pointer()}.data;
  overridden_callback.pfnCallback = DummyVkDebugReportCallback;
  auto fn = reinterpret_cast<PFN_vkCreateDebugReportCallbackEXT>(LDR_PTR(vkGetInstanceProcAddr)(a_0, "vkCreateDebugReportCallbackEXT"));
  return fn(a_0, &overridden_callback, nullptr, a_3);
}

static void FEXFN_IMPL(vkDestroyDebugReportCallbackEXT)(VkInstance a_0, VkDebugReportCallbackEXT a_1, const VkAllocationCallbacks* a_2) {
  auto fn = reinterpret_cast<PFN_vkDestroyDebugReportCallbackEXT>(LDR_PTR(vkGetInstanceProcAddr)(a_0, "vkDestroyDebugReportCallbackEXT"));
  fn(a_0, a_1, nullptr);
}

extern "C" VkBool32 DummyVkDebugUtilsMessengerCallback(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                                       const VkDebugUtilsMessengerCallbackDataEXT*, void*) {
  return VK_FALSE;
}

static VkResult FEXFN_IMPL(vkCreateDebugUtilsMessengerEXT)(VkInstance_T* a_0, guest_layout<const VkDebugUtilsMessengerCreateInfoEXT*> a_1,
                                                           const VkAllocationCallbacks* a_2, VkDebugUtilsMessengerEXT* a_3) {
  auto overridden_callback = host_layout<VkDebugUtilsMessengerCreateInfoEXT> {*a_1.get_pointer()}.data;
  overridden_callback.pfnUserCallback = DummyVkDebugUtilsMessengerCallback;
  auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(LDR_PTR(vkGetInstanceProcAddr)(a_0, "vkCreateDebugUtilsMessengerEXT"));
  return fn(a_0, &overridden_callback, nullptr, a_3);
}

#ifdef IS_32BIT_THUNK
VkResult fexfn_impl_libvulkan_vkEnumeratePhysicalDevices(VkInstance instance, uint32_t* count, guest_layout<VkPhysicalDevice*> devices) {
  if (!devices.get_pointer()) {
    return fexldr_ptr_libvulkan_vkEnumeratePhysicalDevices(instance, count, nullptr);
  }

  auto input_count = *count;
  std::vector<VkPhysicalDevice> out(input_count);
  auto ret = fexldr_ptr_libvulkan_vkEnumeratePhysicalDevices(instance, count, out.data());
  for (size_t i = 0; i < std::min(input_count, *count); ++i) {
    devices.get_pointer()[i] = to_guest(to_host_layout(out[i]));
  }
  return ret;
}

void fexfn_impl_libvulkan_vkGetDeviceQueue(VkDevice device, uint32_t family_index, uint32_t queue_index, guest_layout<VkQueue*> queue) {
  VkQueue out;
  auto fn = reinterpret_cast<PFN_vkGetDeviceQueue>(LDR_PTR(vkGetDeviceProcAddr)(device, "vkGetDeviceQueue"));
  fn(device, family_index, queue_index, &out);
  *queue.get_pointer() = to_guest(to_host_layout(out));
}

VkResult fexfn_impl_libvulkan_vkAllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* info,
                                                       guest_layout<VkCommandBuffer*> buffers) {
  std::vector<VkCommandBuffer> out(info->commandBufferCount);
  auto fn = reinterpret_cast<PFN_vkAllocateCommandBuffers>(LDR_PTR(vkGetDeviceProcAddr)(device, "vkAllocateCommandBuffers"));
  auto ret = fn(device, info, out.data());
  if (ret == VK_SUCCESS) {
    for (size_t i = 0; i < info->commandBufferCount; ++i) {
      buffers.get_pointer()[i] = to_guest(to_host_layout(out[i]));
    }
    TrackCommandBuffers32(device, info->commandPool, out);
  }
  return ret;
}

VkResult fexfn_impl_libvulkan_vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                                          VkMemoryMapFlags flags, guest_layout<void**> data) {
  return MapMemory32(device, memory, offset, size, data);
}

static void FreeHostChain(const void* next) {
  while (next) {
    auto current = static_cast<const VkBaseInStructure*>(next);
    next = current->pNext;
    // The only chained struct whose entry repacker allocates
    if (current->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO) {
      delete[] reinterpret_cast<const VkDeviceGroupDeviceCreateInfo*>(current)->pPhysicalDevices;
    }
    free(const_cast<VkBaseInStructure*>(current));
  }
}

// Default exit repackers copy the host struct back to the guest, and guest input structs can be read-only,
// so the exit repacker only gets copies.
template<typename Guest, typename HostT>
static void ReleaseRepackedInput(Guest guest, HostT host) {
  if constexpr (requires { host.pNext; }) {
    FreeHostChain(host.pNext);
    host.pNext = nullptr;
  }
  fex_apply_custom_repacking_exit(guest, to_host_layout(host));
}

// Allocates storage on the heap that must be de-allocated using delete[] or DeleteRepackedStructArray
template<bool NeedsRepack = true, typename T>
std::span<std::remove_cv_t<T>> RepackStructArray(uint32_t Count, const guest_layout<T*> GuestData) {
  if (!GuestData.get_pointer() || Count == 0) {
    return {};
  }

  auto HostData = new std::remove_cv_t<T>[Count];
  for (size_t i = 0; i < Count; ++i) {
    auto& GuestElement = (const guest_layout<std::remove_cv_t<T>>&)GuestData.get_pointer()[i];
    auto Element = host_layout<std::remove_cv_t<T>> {GuestElement};
    if constexpr (NeedsRepack) {
      fex_apply_custom_repacking_entry(Element, GuestElement);
    }
    HostData[i] = Element.data;
  }
  return {HostData, Count};
}

template<typename T>
void DeleteRepackedStructArray(uint32_t Count, T* HostData, guest_layout<T*>& GuestData) {
  // Optional arrays like pResolveAttachments are null while their count is set
  if (!HostData) {
    return;
  }
  for (uint32_t i = 0; i < Count; ++i) {
    ReleaseRepackedInput(GuestData.get_pointer()[i], HostData[i]);
  }
  delete[] HostData;
}
template<typename T>
static void DeleteRepackedArray(std::span<T> host, guest_layout<const T*>& guest) {
  const T* data = host.data();
  DeleteRepackedStructArray(static_cast<uint32_t>(host.size()), data, guest);
}

template<typename T>
static const T* RepackOptionalStruct(const guest_layout<const T*>& guest) {
  if (!guest.get_pointer()) {
    return nullptr;
  }
  auto host = new host_layout<T> {*guest.get_pointer()};
  fex_apply_custom_repacking_entry(*host, *guest.get_pointer());
  return &host->data;
}

template<typename T>
static void DeleteRepackedOptionalStruct(const T* host, guest_layout<const T*>& guest) {
  if (!host) {
    return;
  }
  ReleaseRepackedInput(*guest.get_pointer(), *host);
  delete reinterpret_cast<const host_layout<T>*>(host);
}

void fexfn_impl_libvulkan_vkCmdSetVertexInputEXT(
  VkCommandBuffer Buffer, uint32_t BindingDescCount, guest_layout<const VkVertexInputBindingDescription2EXT*> GuestBindingDescs,
  uint32_t AttributeDescCount, guest_layout<const VkVertexInputAttributeDescription2EXT*> GuestAttributeDescs) {

  assert(GuestBindingDescs.get_pointer() && BindingDescCount > 0);
  assert(GuestAttributeDescs.get_pointer() && AttributeDescCount > 0);

  auto BindingDescs = RepackStructArray(BindingDescCount, GuestBindingDescs);
  auto AttributeDescs = RepackStructArray(AttributeDescCount, GuestAttributeDescs);

  fexldr_ptr_libvulkan_vkCmdSetVertexInputEXT(Buffer, BindingDescCount, BindingDescs.data(), AttributeDescCount, AttributeDescs.data());

  delete[] AttributeDescs.data();
  delete[] BindingDescs.data();
}

void fexfn_impl_libvulkan_vkUpdateDescriptorSets(VkDevice device, unsigned int descriptorWriteCount,
                                                 guest_layout<const VkWriteDescriptorSet*> pDescriptorWrites, unsigned int descriptorCopyCount,
                                                 guest_layout<const VkCopyDescriptorSet*> pDescriptorCopies) {

  auto HostDescriptorWrites = RepackStructArray(descriptorWriteCount, pDescriptorWrites);
  auto HostDescriptorCopies = RepackStructArray(descriptorCopyCount, pDescriptorCopies);

  auto fn = reinterpret_cast<PFN_vkUpdateDescriptorSets>(LDR_PTR(vkGetDeviceProcAddr)(device, "vkUpdateDescriptorSets"));
  fn(device, descriptorWriteCount, HostDescriptorWrites.data(), descriptorCopyCount, HostDescriptorCopies.data());

  DeleteRepackedArray(HostDescriptorCopies, pDescriptorCopies);
  DeleteRepackedArray(HostDescriptorWrites, pDescriptorWrites);
}

VkResult fexfn_impl_libvulkan_vkQueueSubmit(VkQueue queue, uint32_t submit_count, guest_layout<const VkSubmitInfo*> submit_infos, VkFence fence) {

  auto HostSubmitInfos = RepackStructArray(submit_count, submit_infos);
  auto ret = fexldr_ptr_libvulkan_vkQueueSubmit(queue, submit_count, HostSubmitInfos.data(), fence);
  DeleteRepackedArray(HostSubmitInfos, submit_infos);
  return ret;
}

void fexfn_impl_libvulkan_vkFreeCommandBuffers(VkDevice device, VkCommandPool pool, uint32_t num_buffers,
                                               guest_layout<const VkCommandBuffer*> buffers) {

  auto HostBuffers = RepackStructArray<false>(num_buffers, buffers);
  auto fn = reinterpret_cast<PFN_vkFreeCommandBuffers>(LDR_PTR(vkGetDeviceProcAddr)(device, "vkFreeCommandBuffers"));
  ForgetCommandBuffers32(device, pool, HostBuffers);
  fn(device, pool, num_buffers, HostBuffers.data());
  delete[] HostBuffers.data();
}

VkResult fexfn_impl_libvulkan_vkGetPipelineCacheData(VkDevice device, VkPipelineCache cache, guest_layout<uint32_t*> guest_data_size, void* data) {
  size_t data_size = guest_data_size.get_pointer()->data;
  auto fn = reinterpret_cast<PFN_vkGetPipelineCacheData>(LDR_PTR(vkGetDeviceProcAddr)(device, "vkGetPipelineCacheData"));
  auto ret = fn(device, cache, &data_size, data);
  *guest_data_size.get_pointer() = data_size;
  return ret;
}

#endif

#ifdef IS_32BIT_THUNK
static PFN_vkVoidFunction LookupCustom32Function(std::string_view name, VkInstance instance, VkDevice device);
static PFN_vkVoidFunction RememberHost32Function(std::string_view name, PFN_vkVoidFunction fn);
#endif

static PFN_vkVoidFunction LookupCustomVulkanFunction(const char* a_1) {
  using namespace std::string_view_literals;

  if (a_1 == "vkCreateShaderModule"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkCreateShaderModule;
  } else if (a_1 == "vkCreateInstance"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkCreateInstance;
  } else if (a_1 == "vkCreateDevice"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkCreateDevice;
  } else if (a_1 == "vkAllocateMemory"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkAllocateMemory;
  } else if (a_1 == "vkFreeMemory"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkFreeMemory;
  } else if (a_1 == "vkAcquireXlibDisplayEXT"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkAcquireXlibDisplayEXT;
  } else if (a_1 == "vkGetRandROutputDisplayEXT"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkGetRandROutputDisplayEXT;
  } else if (a_1 == "vkGetPhysicalDeviceXcbPresentationSupportKHR"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkGetPhysicalDeviceXcbPresentationSupportKHR;
  } else if (a_1 == "vkGetPhysicalDeviceXlibPresentationSupportKHR"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkGetPhysicalDeviceXlibPresentationSupportKHR;
#ifdef IS_32BIT_THUNK
  } else if (a_1 == "vkAllocateCommandBuffers"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkAllocateCommandBuffers;
  } else if (a_1 == "vkEnumeratePhysicalDevices"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkEnumeratePhysicalDevices;
  } else if (a_1 == "vkFreeCommandBuffers"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkFreeCommandBuffers;
  } else if (a_1 == "vkGetDeviceQueue"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkGetDeviceQueue;
  } else if (a_1 == "vkGetPipelineCacheData"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkGetPipelineCacheData;
  } else if (a_1 == "vkMapMemory"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkMapMemory;
  } else if (a_1 == "vkQueueSubmit"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkQueueSubmit;
  } else if (a_1 == "vkCmdSetVertexInputEXT"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkCmdSetVertexInputEXT;
  } else if (a_1 == "vkUpdateDescriptorSets"sv) {
    return (PFN_vkVoidFunction)fexfn_impl_libvulkan_vkUpdateDescriptorSets;
#endif
  }
  return nullptr;
}

static PFN_vkVoidFunction FEXFN_IMPL(vkGetDeviceProcAddr)(VkDevice a_0, const char* a_1) {
  // Just return the host facing function pointer
  // The guest will handle mapping if this exists

  // Check for functions with custom implementations first
  if (auto ptr = LookupCustomVulkanFunction(a_1)) {
    return ptr;
  }
#ifdef IS_32BIT_THUNK
  if (auto ptr = LookupCustom32Function(a_1, nullptr, a_0)) {
    return ptr;
  }
  return RememberHost32Function(a_1, LDR_PTR(vkGetDeviceProcAddr)(a_0, a_1));
#else
  return LDR_PTR(vkGetDeviceProcAddr)(a_0, a_1);
#endif
}

static PFN_vkVoidFunction FEXFN_IMPL(vkGetInstanceProcAddr)(VkInstance a_0, const char* a_1) {
  // Just return the host facing function pointer
  // The guest will handle mapping if it exists

  if (!SetupInstance && a_0) {
    DoSetupWithInstance(a_0);
  }

  // Check for functions with custom implementations first
  if (auto ptr = LookupCustomVulkanFunction(a_1)) {
    // If this function belongs to an instance extension, requery its address.
    // This ensures fexldr_ptr_* is valid if the application creates a minimal
    // VkInstance with no extensions before creating its actual instance.
    using namespace std::string_view_literals;
    if (a_1 == "vkGetRandROutputDisplayEXT"sv && !LDR_PTR(vkGetRandROutputDisplayEXT)) {
      (void*&)LDR_PTR(vkGetRandROutputDisplayEXT) = (void*)LDR_PTR(vkGetInstanceProcAddr)(a_0, "vkGetRandROutputDisplayEXT");
    }
    if (a_1 == "vkAcquireXlibDisplayEXT"sv && !LDR_PTR(vkAcquireXlibDisplayEXT)) {
      (void*&)LDR_PTR(vkAcquireXlibDisplayEXT) = (void*)LDR_PTR(vkGetInstanceProcAddr)(a_0, "vkAcquireXlibDisplayEXT");
    }
    const char* XcbPresent = "vkGetPhysicalDeviceXcbPresentationSupportKHR";
    if (a_1 == std::string_view {XcbPresent} && !LDR_PTR(vkGetPhysicalDeviceXcbPresentationSupportKHR)) {
      (void*&)LDR_PTR(vkGetPhysicalDeviceXcbPresentationSupportKHR) = (void*)LDR_PTR(vkGetInstanceProcAddr)(a_0, XcbPresent);
    }
    const char* XlibPresent = "vkGetPhysicalDeviceXlibPresentationSupportKHR";
    if (a_1 == std::string_view {XlibPresent} && !LDR_PTR(vkGetPhysicalDeviceXlibPresentationSupportKHR)) {
      (void*&)LDR_PTR(vkGetPhysicalDeviceXlibPresentationSupportKHR) = (void*)LDR_PTR(vkGetInstanceProcAddr)(a_0, XlibPresent);
    }

    return ptr;
  }
#ifdef IS_32BIT_THUNK
  if (auto ptr = LookupCustom32Function(a_1, a_0, nullptr)) {
    return ptr;
  }
  return RememberHost32Function(a_1, LDR_PTR(vkGetInstanceProcAddr)(a_0, a_1));
#else
  return LDR_PTR(vkGetInstanceProcAddr)(a_0, a_1);
#endif
}

#ifdef IS_32BIT_THUNK
template<VkStructureType TypeIndex, typename Type>
static VkBaseOutStructure* convert(const guest_layout<VkBaseOutStructure>* source) {
  // Using malloc here since no easily available type information is available at the time of destruction.
  auto typed_source = reinterpret_cast<const guest_layout<Type>*>(source);
  auto child_mem = (char*)aligned_alloc(alignof(host_layout<Type>), sizeof(host_layout<Type>));
  auto child = new (child_mem) host_layout<Type> {*typed_source};

  fex_custom_repack_entry(*child, *typed_source);

  return reinterpret_cast<VkBaseOutStructure*>(&child->data);
}

template<VkStructureType TypeIndex, typename Type>
static void convert_to_guest(void* into, const VkBaseOutStructure* from) {
  auto typed_into = reinterpret_cast<guest_layout<Type>*>(into);
  auto oldNext = typed_into->data.pNext; // TODO: This assumes Vulkan never modifies pNext internally
  *typed_into = to_guest(to_host_layout(*(Type*)from));
  typed_into->data.pNext = oldNext;

  fex_custom_repack_exit(*typed_into, to_host_layout(*(Type*)from));
}

template<VkStructureType TypeIndex, typename Type>
inline constexpr std::pair<VkStructureType, std::pair<VkBaseOutStructure* (*)(const guest_layout<VkBaseOutStructure>*), void (*)(void*, const VkBaseOutStructure*)>>
  converters = {TypeIndex, {convert<TypeIndex, Type>, convert_to_guest<TypeIndex, Type>}};

// NOTE: Not all Vulkan structures with pNext members are listed here. This is because excluding structs exclusively used as top-level entries is useful to detect repacking bugs.
static std::unordered_map<VkStructureType, std::pair<VkBaseOutStructure* (*)(const guest_layout<VkBaseOutStructure>*), void (*)(void*, const VkBaseOutStructure*)>> next_handlers {
  converters<VkStructureType::VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_MOTION_INFO_NV, VkAccelerationStructureMotionInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_AMIGO_PROFILING_SUBMIT_INFO_SEC, VkAmigoProfilingSubmitInfoSEC>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT, VkAttachmentDescriptionStencilLayout>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT, VkAttachmentReferenceStencilLayout>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_ATTACHMENT_SAMPLE_COUNT_INFO_AMD, VkAttachmentSampleCountInfoAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_DEVICE_GROUP_INFO, VkBindBufferMemoryDeviceGroupInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_DEVICE_GROUP_INFO, VkBindImageMemoryDeviceGroupInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR, VkBindImageMemorySwapchainInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO, VkBindImagePlaneMemoryInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_CREATE_INFO_EXT, VkBufferDeviceAddressCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO, VkBufferOpaqueCaptureAddressCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR, VkBufferUsageFlags2CreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT, VkCommandBufferInheritanceConditionalRenderingInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO, VkCommandBufferInheritanceRenderingInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDER_PASS_TRANSFORM_INFO_QCOM, VkCommandBufferInheritanceRenderPassTransformInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_VIEWPORT_SCISSOR_INFO_NV, VkCommandBufferInheritanceViewportScissorInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_COPY_COMMAND_TRANSFORM_INFO_QCOM, VkCopyCommandTransformInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEBUG_REPORT_CALLBACK_CREATE_INFO_EXT, VkDebugReportCallbackCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT, VkDebugUtilsMessengerCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, VkDebugUtilsObjectNameInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_BUFFER_CREATE_INFO_NV, VkDedicatedAllocationBufferCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_IMAGE_CREATE_INFO_NV, VkDedicatedAllocationImageCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEDICATED_ALLOCATION_MEMORY_ALLOCATE_INFO_NV, VkDedicatedAllocationMemoryAllocateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, VkDepthBiasRepresentationInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_PUSH_DESCRIPTOR_BUFFER_HANDLE_EXT, VkDescriptorBufferBindingPushDescriptorBufferHandleEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO, VkDescriptorPoolInlineUniformBlockCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, VkDescriptorSetLayoutBindingFlagsCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO, VkDescriptorSetVariableDescriptorCountAllocateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT, VkDescriptorSetVariableDescriptorCountLayoutSupport>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT, VkDeviceAddressBindingCallbackDataEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV, VkDeviceDiagnosticsConfigCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_GROUP_COMMAND_BUFFER_BEGIN_INFO, VkDeviceGroupCommandBufferBeginInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR, VkDeviceGroupPresentInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_GROUP_RENDER_PASS_BEGIN_INFO, VkDeviceGroupRenderPassBeginInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_GROUP_SUBMIT_INFO, VkDeviceGroupSubmitInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_GROUP_SWAPCHAIN_CREATE_INFO_KHR, VkDeviceGroupSwapchainCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_MEMORY_OVERALLOCATION_CREATE_INFO_AMD, VkDeviceMemoryOverallocationCreateInfoAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO, VkDevicePrivateDataCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR, VkDeviceQueueGlobalPriorityCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DISPLAY_NATIVE_HDR_SURFACE_CAPABILITIES_AMD, VkDisplayNativeHdrSurfaceCapabilitiesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DISPLAY_PRESENT_INFO_KHR, VkDisplayPresentInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO, VkExportFenceCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, VkExportMemoryAllocateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO_NV, VkExportMemoryAllocateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, VkExportSemaphoreCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES, VkExternalImageFormatProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_ACQUIRE_UNMODIFIED_EXT, VkExternalMemoryAcquireUnmodifiedEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, VkExternalMemoryBufferCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, VkExternalMemoryImageCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO_NV, VkExternalMemoryImageCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_FILTER_CUBIC_IMAGE_VIEW_IMAGE_FORMAT_PROPERTIES_EXT, VkFilterCubicImageViewImageFormatPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3, VkFormatProperties3>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT, VkGraphicsPipelineLibraryCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT, VkHostImageCopyDevicePerformanceQueryEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_CONTROL_EXT, VkImageCompressionControlEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT, VkImageCompressionPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT, VkImageDrmFormatModifierListCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, VkImageFormatListCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, VkImagePlaneMemoryRequirementsInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO, VkImageStencilUsageCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR, VkImageSwapchainCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_VIEW_ASTC_DECODE_MODE_EXT, VkImageViewASTCDecodeModeEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT, VkImageViewMinLodCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_VIEW_SAMPLE_WEIGHT_CREATE_INFO_QCOM, VkImageViewSampleWeightCreateInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT, VkImageViewSlicedCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, VkImageViewUsageCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, VkImportMemoryFdInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, VkMemoryAllocateFlagsInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, VkMemoryBarrier2>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, VkMemoryDedicatedAllocateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, VkMemoryDedicatedRequirements>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO, VkMemoryOpaqueCaptureAddressAllocateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT, VkMemoryPriorityAllocateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_INFO_EXT, VkMultisampledRenderToSingleSampledInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MULTIVIEW_PER_VIEW_ATTRIBUTES_INFO_NVX, VkMultiviewPerViewAttributesInfoNVX>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MULTIVIEW_PER_VIEW_RENDER_AREAS_RENDER_PASS_BEGIN_INFO_QCOM, VkMultiviewPerViewRenderAreasRenderPassBeginInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_INFO_NV, VkOpticalFlowImageFormatInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PERFORMANCE_QUERY_SUBMIT_INFO_KHR, VkPerformanceQuerySubmitInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, VkPhysicalDevice16BitStorageFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT, VkPhysicalDevice4444FormatsFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, VkPhysicalDevice8BitStorageFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, VkPhysicalDeviceAccelerationStructureFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR, VkPhysicalDeviceAccelerationStructurePropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT, VkPhysicalDeviceAddressBindingReportFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_AMIGO_PROFILING_FEATURES_SEC, VkPhysicalDeviceAmigoProfilingFeaturesSEC>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT, VkPhysicalDeviceASTCDecodeFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_FEATURES_EXT, VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT, VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT, VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT, VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT, VkPhysicalDeviceBorderColorSwizzleFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, VkPhysicalDeviceBufferDeviceAddressFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT, VkPhysicalDeviceBufferDeviceAddressFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_CULLING_SHADER_FEATURES_HUAWEI, VkPhysicalDeviceClusterCullingShaderFeaturesHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_CULLING_SHADER_PROPERTIES_HUAWEI, VkPhysicalDeviceClusterCullingShaderPropertiesHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD, VkPhysicalDeviceCoherentMemoryFeaturesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT, VkPhysicalDeviceColorWriteEnableFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV, VkPhysicalDeviceComputeShaderDerivativesFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT, VkPhysicalDeviceConditionalRenderingFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT, VkPhysicalDeviceConservativeRasterizationPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, VkPhysicalDeviceCooperativeMatrixFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV, VkPhysicalDeviceCooperativeMatrixFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR, VkPhysicalDeviceCooperativeMatrixPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_NV, VkPhysicalDeviceCooperativeMatrixPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_NV, VkPhysicalDeviceCopyMemoryIndirectFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_PROPERTIES_NV, VkPhysicalDeviceCopyMemoryIndirectPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CORNER_SAMPLED_IMAGE_FEATURES_NV, VkPhysicalDeviceCornerSampledImageFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COVERAGE_REDUCTION_MODE_FEATURES_NV, VkPhysicalDeviceCoverageReductionModeFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT, VkPhysicalDeviceCustomBorderColorFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT, VkPhysicalDeviceCustomBorderColorPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEDICATED_ALLOCATION_IMAGE_ALIASING_FEATURES_NV, VkPhysicalDeviceDedicatedAllocationImageAliasingFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT, VkPhysicalDeviceDepthBiasControlFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT, VkPhysicalDeviceDepthClampZeroOneFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT, VkPhysicalDeviceDepthClipControlFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT, VkPhysicalDeviceDepthClipEnableFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES, VkPhysicalDeviceDepthStencilResolveProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_DENSITY_MAP_PROPERTIES_EXT, VkPhysicalDeviceDescriptorBufferDensityMapPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT, VkPhysicalDeviceDescriptorBufferFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT, VkPhysicalDeviceDescriptorBufferPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES, VkPhysicalDeviceDescriptorIndexingFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES, VkPhysicalDeviceDescriptorIndexingProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_SET_HOST_MAPPING_FEATURES_VALVE, VkPhysicalDeviceDescriptorSetHostMappingFeaturesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_COMPUTE_FEATURES_NV, VkPhysicalDeviceDeviceGeneratedCommandsComputeFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_NV, VkPhysicalDeviceDeviceGeneratedCommandsFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_NV, VkPhysicalDeviceDeviceGeneratedCommandsPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT, VkPhysicalDeviceDeviceMemoryReportFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV, VkPhysicalDeviceDiagnosticsConfigFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DISCARD_RECTANGLE_PROPERTIES_EXT, VkPhysicalDeviceDiscardRectanglePropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, VkPhysicalDeviceDriverProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT, VkPhysicalDeviceDrmPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, VkPhysicalDeviceDynamicRenderingFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT, VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXCLUSIVE_SCISSOR_FEATURES_NV, VkPhysicalDeviceExclusiveScissorFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT, VkPhysicalDeviceExtendedDynamicState2FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT, VkPhysicalDeviceExtendedDynamicState3FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT, VkPhysicalDeviceExtendedDynamicState3PropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT, VkPhysicalDeviceExtendedDynamicStateFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO, VkPhysicalDeviceExternalImageFormatInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT, VkPhysicalDeviceExternalMemoryHostPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_RDMA_FEATURES_NV, VkPhysicalDeviceExternalMemoryRDMAFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT, VkPhysicalDeviceFaultFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, VkPhysicalDeviceFeatures2>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES, VkPhysicalDeviceFloatControlsProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_2_FEATURES_EXT, VkPhysicalDeviceFragmentDensityMap2FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_2_PROPERTIES_EXT, VkPhysicalDeviceFragmentDensityMap2PropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_FEATURES_EXT, VkPhysicalDeviceFragmentDensityMapFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_OFFSET_FEATURES_QCOM, VkPhysicalDeviceFragmentDensityMapOffsetFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_OFFSET_PROPERTIES_QCOM, VkPhysicalDeviceFragmentDensityMapOffsetPropertiesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_PROPERTIES_EXT, VkPhysicalDeviceFragmentDensityMapPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR, VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_PROPERTIES_KHR, VkPhysicalDeviceFragmentShaderBarycentricPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT, VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_ENUMS_FEATURES_NV, VkPhysicalDeviceFragmentShadingRateEnumsFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_ENUMS_PROPERTIES_NV, VkPhysicalDeviceFragmentShadingRateEnumsPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR, VkPhysicalDeviceFragmentShadingRateFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR, VkPhysicalDeviceFragmentShadingRatePropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR, VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT, VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT, VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT, VkPhysicalDeviceHostImageCopyFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT, VkPhysicalDeviceHostImageCopyPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES, VkPhysicalDeviceHostQueryResetFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, VkPhysicalDeviceIDProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT, VkPhysicalDeviceImage2DViewOf3DFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT, VkPhysicalDeviceImageCompressionControlFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_FEATURES_EXT, VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT, VkPhysicalDeviceImageDrmFormatModifierInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES, VkPhysicalDeviceImagelessFramebufferFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_FEATURES_QCOM, VkPhysicalDeviceImageProcessingFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_PROPERTIES_QCOM, VkPhysicalDeviceImageProcessingPropertiesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES, VkPhysicalDeviceImageRobustnessFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT, VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_IMAGE_FORMAT_INFO_EXT, VkPhysicalDeviceImageViewImageFormatInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT, VkPhysicalDeviceImageViewMinLodFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT, VkPhysicalDeviceIndexTypeUint8FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INHERITED_VIEWPORT_SCISSOR_FEATURES_NV, VkPhysicalDeviceInheritedViewportScissorFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES, VkPhysicalDeviceInlineUniformBlockFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES, VkPhysicalDeviceInlineUniformBlockProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INVOCATION_MASK_FEATURES_HUAWEI, VkPhysicalDeviceInvocationMaskFeaturesHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_DITHERING_FEATURES_EXT, VkPhysicalDeviceLegacyDitheringFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINEAR_COLOR_ATTACHMENT_FEATURES_NV, VkPhysicalDeviceLinearColorAttachmentFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT, VkPhysicalDeviceLineRasterizationFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT, VkPhysicalDeviceLineRasterizationPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, VkPhysicalDeviceMaintenance3Properties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES, VkPhysicalDeviceMaintenance4Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES, VkPhysicalDeviceMaintenance4Properties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, VkPhysicalDeviceMaintenance5FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR, VkPhysicalDeviceMaintenance5PropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT, VkPhysicalDeviceMemoryBudgetPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_DECOMPRESSION_FEATURES_NV, VkPhysicalDeviceMemoryDecompressionFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_DECOMPRESSION_PROPERTIES_NV, VkPhysicalDeviceMemoryDecompressionPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT, VkPhysicalDeviceMemoryPriorityFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT, VkPhysicalDeviceMeshShaderFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_NV, VkPhysicalDeviceMeshShaderFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT, VkPhysicalDeviceMeshShaderPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_NV, VkPhysicalDeviceMeshShaderPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT, VkPhysicalDeviceMultiDrawFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT, VkPhysicalDeviceMultiDrawPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_FEATURES_EXT, VkPhysicalDeviceMultisampledRenderToSingleSampledFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES, VkPhysicalDeviceMultiviewFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PER_VIEW_ATTRIBUTES_PROPERTIES_NVX, VkPhysicalDeviceMultiviewPerViewAttributesPropertiesNVX>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PER_VIEW_RENDER_AREAS_FEATURES_QCOM, VkPhysicalDeviceMultiviewPerViewRenderAreasFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PER_VIEW_VIEWPORTS_FEATURES_QCOM, VkPhysicalDeviceMultiviewPerViewViewportsFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES, VkPhysicalDeviceMultiviewProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT, VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT, VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT, VkPhysicalDeviceOpacityMicromapFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT, VkPhysicalDeviceOpacityMicromapPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV, VkPhysicalDeviceOpticalFlowFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_PROPERTIES_NV, VkPhysicalDeviceOpticalFlowPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT, VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT, VkPhysicalDevicePCIBusInfoPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR, VkPhysicalDevicePerformanceQueryFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_PROPERTIES_KHR, VkPhysicalDevicePerformanceQueryPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES, VkPhysicalDevicePipelineCreationCacheControlFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_EXT, VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT, VkPhysicalDevicePipelinePropertiesFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES_EXT, VkPhysicalDevicePipelineProtectedAccessFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT, VkPhysicalDevicePipelineRobustnessFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES_EXT, VkPhysicalDevicePipelineRobustnessPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES, VkPhysicalDevicePointClippingProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_BARRIER_FEATURES_NV, VkPhysicalDevicePresentBarrierFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR, VkPhysicalDevicePresentIdFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR, VkPhysicalDevicePresentWaitFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT, VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT, VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES, VkPhysicalDevicePrivateDataFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES, VkPhysicalDeviceProtectedMemoryFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES, VkPhysicalDeviceProtectedMemoryProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT, VkPhysicalDeviceProvokingVertexFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT, VkPhysicalDeviceProvokingVertexPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR, VkPhysicalDevicePushDescriptorPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_FEATURES_EXT, VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, VkPhysicalDeviceRayQueryFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV, VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV, VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR, VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MOTION_BLUR_FEATURES_NV, VkPhysicalDeviceRayTracingMotionBlurFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, VkPhysicalDeviceRayTracingPipelineFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR, VkPhysicalDeviceRayTracingPipelinePropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR, VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PROPERTIES_NV, VkPhysicalDeviceRayTracingPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_REPRESENTATIVE_FRAGMENT_TEST_FEATURES_NV, VkPhysicalDeviceRepresentativeFragmentTestFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT, VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT, VkPhysicalDeviceRobustness2FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT, VkPhysicalDeviceRobustness2PropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT, VkPhysicalDeviceSampleLocationsPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES, VkPhysicalDeviceSamplerFilterMinmaxProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES, VkPhysicalDeviceSamplerYcbcrConversionFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES, VkPhysicalDeviceScalarBlockLayoutFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES, VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT, VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT, VkPhysicalDeviceShaderAtomicFloatFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES, VkPhysicalDeviceShaderAtomicInt64Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR, VkPhysicalDeviceShaderClockFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_FEATURES_ARM, VkPhysicalDeviceShaderCoreBuiltinsFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_PROPERTIES_ARM, VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD, VkPhysicalDeviceShaderCoreProperties2AMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD, VkPhysicalDeviceShaderCorePropertiesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_ARM, VkPhysicalDeviceShaderCorePropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES, VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES, VkPhysicalDeviceShaderDrawParametersFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EARLY_AND_LATE_FRAGMENT_TESTS_FEATURES_AMD, VkPhysicalDeviceShaderEarlyAndLateFragmentTestsFeaturesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, VkPhysicalDeviceShaderFloat16Int8Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT, VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_FOOTPRINT_FEATURES_NV, VkPhysicalDeviceShaderImageFootprintFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES, VkPhysicalDeviceShaderIntegerDotProductFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES, VkPhysicalDeviceShaderIntegerDotProductProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_FUNCTIONS_2_FEATURES_INTEL, VkPhysicalDeviceShaderIntegerFunctions2FeaturesINTEL>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT, VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_PROPERTIES_EXT, VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT, VkPhysicalDeviceShaderObjectFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT, VkPhysicalDeviceShaderObjectPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV, VkPhysicalDeviceShaderSMBuiltinsFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV, VkPhysicalDeviceShaderSMBuiltinsPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES, VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR, VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES, VkPhysicalDeviceShaderTerminateInvocationFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TILE_IMAGE_FEATURES_EXT, VkPhysicalDeviceShaderTileImageFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TILE_IMAGE_PROPERTIES_EXT, VkPhysicalDeviceShaderTileImagePropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADING_RATE_IMAGE_FEATURES_NV, VkPhysicalDeviceShadingRateImageFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADING_RATE_IMAGE_PROPERTIES_NV, VkPhysicalDeviceShadingRateImagePropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, VkPhysicalDeviceSubgroupProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES, VkPhysicalDeviceSubgroupSizeControlFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, VkPhysicalDeviceSubgroupSizeControlProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT, VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_SHADING_FEATURES_HUAWEI, VkPhysicalDeviceSubpassShadingFeaturesHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBPASS_SHADING_PROPERTIES_HUAWEI, VkPhysicalDeviceSubpassShadingPropertiesHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT, VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES, VkPhysicalDeviceSynchronization2Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT, VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES, VkPhysicalDeviceTexelBufferAlignmentProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES, VkPhysicalDeviceTextureCompressionASTCHDRFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_PROPERTIES_FEATURES_QCOM, VkPhysicalDeviceTilePropertiesFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES, VkPhysicalDeviceTimelineSemaphoreFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES, VkPhysicalDeviceTimelineSemaphoreProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, VkPhysicalDeviceTransformFeedbackFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT, VkPhysicalDeviceTransformFeedbackPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES, VkPhysicalDeviceUniformBufferStandardLayoutFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES, VkPhysicalDeviceVariablePointersFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT, VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT, VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT, VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, VkPhysicalDeviceVulkan11Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, VkPhysicalDeviceVulkan11Properties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, VkPhysicalDeviceVulkan12Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, VkPhysicalDeviceVulkan12Properties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, VkPhysicalDeviceVulkan13Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES, VkPhysicalDeviceVulkan13Properties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, VkPhysicalDeviceVulkanMemoryModelFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR, VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT, VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT, VkPhysicalDeviceYcbcrImageArraysFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES, VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT, VkPipelineColorBlendAdvancedStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT, VkPipelineColorWriteCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_COMPILER_CONTROL_CREATE_INFO_AMD, VkPipelineCompilerControlCreateInfoAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_COVERAGE_MODULATION_STATE_CREATE_INFO_NV, VkPipelineCoverageModulationStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_COVERAGE_REDUCTION_STATE_CREATE_INFO_NV, VkPipelineCoverageReductionStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_COVERAGE_TO_COLOR_STATE_CREATE_INFO_NV, VkPipelineCoverageToColorStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR, VkPipelineCreateFlags2CreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT, VkPipelineDiscardRectangleStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_ENUM_STATE_CREATE_INFO_NV, VkPipelineFragmentShadingRateEnumStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR, VkPipelineFragmentShadingRateStateCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, VkPipelineLibraryCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT, VkPipelineRasterizationConservativeStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT, VkPipelineRasterizationDepthClipStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT, VkPipelineRasterizationLineStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT, VkPipelineRasterizationProvokingVertexStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_RASTERIZATION_ORDER_AMD, VkPipelineRasterizationStateRasterizationOrderAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT, VkPipelineRasterizationStateStreamCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, VkPipelineRenderingCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_REPRESENTATIVE_FRAGMENT_TEST_STATE_CREATE_INFO_NV, VkPipelineRepresentativeFragmentTestStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT, VkPipelineRobustnessCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT, VkPipelineSampleLocationsStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_MODULE_IDENTIFIER_CREATE_INFO_EXT, VkPipelineShaderStageModuleIdentifierCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO, VkPipelineTessellationDomainOriginStateCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT, VkPipelineVertexInputDivisorStateCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT, VkPipelineViewportDepthClipControlCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_EXCLUSIVE_SCISSOR_STATE_CREATE_INFO_NV, VkPipelineViewportExclusiveScissorStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV, VkPipelineViewportSwizzleStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_W_SCALING_STATE_CREATE_INFO_NV, VkPipelineViewportWScalingStateCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PRESENT_ID_KHR, VkPresentIdKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO, VkProtectedSubmitInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR, VkQueryPoolPerformanceCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_QUERY_CREATE_INFO_INTEL, VkQueryPoolPerformanceQueryCreateInfoINTEL>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUEUE_FAMILY_CHECKPOINT_PROPERTIES_2_NV, VkQueueFamilyCheckpointProperties2NV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUEUE_FAMILY_CHECKPOINT_PROPERTIES_NV, VkQueueFamilyCheckpointPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR, VkQueueFamilyGlobalPriorityPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUEUE_FAMILY_QUERY_RESULT_STATUS_PROPERTIES_KHR, VkQueueFamilyQueryResultStatusPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR, VkQueueFamilyVideoPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_INFO_EXT, VkRenderingFragmentDensityMapAttachmentInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR, VkRenderingFragmentShadingRateAttachmentInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO, VkRenderPassAttachmentBeginInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_CONTROL_EXT, VkRenderPassCreationControlEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_CREATION_FEEDBACK_CREATE_INFO_EXT, VkRenderPassCreationFeedbackCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_FRAGMENT_DENSITY_MAP_CREATE_INFO_EXT, VkRenderPassFragmentDensityMapCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO, VkRenderPassInputAttachmentAspectCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO, VkRenderPassMultiviewCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_SUBPASS_FEEDBACK_CREATE_INFO_EXT, VkRenderPassSubpassFeedbackCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_TRANSFORM_BEGIN_INFO_QCOM, VkRenderPassTransformBeginInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, VkSampleLocationsInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT, VkSamplerBorderColorComponentMappingCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT, VkSamplerCustomBorderColorCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO, VkSamplerReductionModeCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES, VkSamplerYcbcrConversionImageFormatProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO, VkSamplerYcbcrConversionInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, VkSemaphoreTypeCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, VkShaderModuleCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SHADER_MODULE_VALIDATION_CACHE_CREATE_INFO_EXT, VkShaderModuleValidationCacheCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SHARED_PRESENT_SURFACE_CAPABILITIES_KHR, VkSharedPresentSurfaceCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SUBPASS_FRAGMENT_DENSITY_MAP_OFFSET_END_INFO_QCOM, VkSubpassFragmentDensityMapOffsetEndInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SUBPASS_RESOLVE_PERFORMANCE_QUERY_EXT, VkSubpassResolvePerformanceQueryEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SUBPASS_SHADING_PIPELINE_CREATE_INFO_HUAWEI, VkSubpassShadingPipelineCreateInfoHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SUBRESOURCE_HOST_MEMCPY_SIZE_EXT, VkSubresourceHostMemcpySizeEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_BARRIER_NV, VkSurfaceCapabilitiesPresentBarrierNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_EXT, VkSurfacePresentModeCompatibilityEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_EXT, VkSurfacePresentModeEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_EXT, VkSurfacePresentScalingCapabilitiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR, VkSurfaceProtectedCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_COUNTER_CREATE_INFO_EXT, VkSwapchainCounterCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_DISPLAY_NATIVE_HDR_CREATE_INFO_AMD, VkSwapchainDisplayNativeHdrCreateInfoAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_BARRIER_CREATE_INFO_NV, VkSwapchainPresentBarrierCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT, VkSwapchainPresentFenceInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT, VkSwapchainPresentModeInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT, VkSwapchainPresentModesCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_EXT, VkSwapchainPresentScalingCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TEXTURE_LOD_GATHER_FORMAT_PROPERTIES_AMD, VkTextureLODGatherFormatPropertiesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, VkTimelineSemaphoreSubmitInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT, VkValidationFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VALIDATION_FLAGS_EXT, VkValidationFlagsEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR, VkVideoDecodeCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR, VkVideoDecodeH264CapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR, VkVideoDecodeH264DpbSlotInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR, VkVideoDecodeH264PictureInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR, VkVideoDecodeH264ProfileInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_CAPABILITIES_KHR, VkVideoDecodeH265CapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_DPB_SLOT_INFO_KHR, VkVideoDecodeH265DpbSlotInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PICTURE_INFO_KHR, VkVideoDecodeH265PictureInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PROFILE_INFO_KHR, VkVideoDecodeH265ProfileInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_DECODE_USAGE_INFO_KHR, VkVideoDecodeUsageInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, VkVideoProfileInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, VkWriteDescriptorSetAccelerationStructureKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_NV, VkWriteDescriptorSetAccelerationStructureNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR, VkAccelerationStructureTrianglesOpacityMicromapKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT, VkAttachmentFeedbackLoopInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS, VkBindMemoryStatus>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BLIT_IMAGE_CUBIC_WEIGHTS_INFO_QCOM, VkBlitImageCubicWeightsInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_ALIGNMENT_ALLOCATE_INFO_VALVE, VkBufferDeviceAddressAlignmentAllocateInfoVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_INDIRECT_BUFFER_INFO_NV, VkComputePipelineIndirectBufferInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_CU_MODULE_TEXTURING_MODE_CREATE_INFO_NVX, VkCuModuleTexturingModeCreateInfoNVX>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_CUSTOM_RESOLVE_CREATE_INFO_EXT, VkCustomResolveCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_OPTICAL_FLOW_IMAGE_FORMAT_INFO_ARM, VkDataGraphOpticalFlowImageFormatInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_BUILTIN_MODEL_CREATE_INFO_QCOM, VkDataGraphPipelineBuiltinModelCreateInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_COMPILER_CONTROL_CREATE_INFO_ARM, VkDataGraphPipelineCompilerControlCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CONSTANT_TENSOR_SEMI_STRUCTURED_SPARSITY_INFO_ARM, VkDataGraphPipelineConstantTensorSemiStructuredSparsityInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_IDENTIFIER_CREATE_INFO_ARM, VkDataGraphPipelineIdentifierCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_NEURAL_STATISTICS_CREATE_INFO_ARM, VkDataGraphPipelineNeuralStatisticsCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_OPTICAL_FLOW_CREATE_INFO_ARM, VkDataGraphPipelineOpticalFlowCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_OPTICAL_FLOW_DISPATCH_INFO_ARM, VkDataGraphPipelineOpticalFlowDispatchInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_IMAGE_LAYOUT_ARM, VkDataGraphPipelineResourceInfoImageLayoutARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_NEURAL_STATISTICS_CREATE_INFO_ARM, VkDataGraphPipelineSessionNeuralStatisticsCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DATA_GRAPH_PROCESSING_ENGINE_CREATE_INFO_ARM, VkDataGraphProcessingEngineCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DESCRIPTOR_GET_TENSOR_INFO_ARM, VkDescriptorGetTensorInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_FAULT_SHADER_ABORT_MESSAGE_INFO_KHR, VkDeviceFaultShaderAbortMessageInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_GROUP_BIND_SPARSE_INFO, VkDeviceGroupBindSparseInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_GROUP_DEVICE_CREATE_INFO, VkDeviceGroupDeviceCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_PIPELINE_BINARY_INTERNAL_CACHE_CONTROL_KHR, VkDevicePipelineBinaryInternalCacheControlKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DEVICE_QUEUE_SHADER_CORE_CONTROL_CREATE_INFO_ARM, VkDeviceQueueShaderCoreControlCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DISPLAY_MODE_STEREO_PROPERTIES_NV, VkDisplayModeStereoPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_DISPLAY_SURFACE_STEREO_CREATE_INFO_NV, VkDisplaySurfaceStereoCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXTERNAL_COMPUTE_QUEUE_DEVICE_CREATE_INFO_NV, VkExternalComputeQueueDeviceCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_TENSOR_CREATE_INFO_ARM, VkExternalMemoryTensorCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_4_KHR, VkFormatProperties4KHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_FRAME_BOUNDARY_EXT, VkFrameBoundaryEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_FRAME_BOUNDARY_TENSORS_ARM, VkFrameBoundaryTensorsARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT, VkGeneratedCommandsPipelineInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_GENERATED_COMMANDS_SHADER_INFO_EXT, VkGeneratedCommandsShaderInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_HDR_VIVID_DYNAMIC_METADATA_HUAWEI, VkHdrVividDynamicMetadataHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_ALIGNMENT_CONTROL_CREATE_INFO_MESA, VkImageAlignmentControlCreateInfoMESA>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR, VkImageCreateFlags2CreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_2_CREATE_INFO_KHR, VkImageStencilUsage2CreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_TILING_CONTROL_CREATE_INFO_EXT, VkImageTilingControlCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR, VkImageUsageFlags2CreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_2_CREATE_INFO_KHR, VkImageViewUsage2CreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, VkImportMemoryHostPointerInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_PUSH_DATA_TOKEN_NV, VkIndirectCommandsLayoutPushDataTokenNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV, VkLatencySubmissionPresentIdNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_LATENCY_SURFACE_CAPABILITIES_NV, VkLatencySurfaceCapabilitiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_BARRIER_ACCESS_FLAGS_3_KHR, VkMemoryBarrierAccessFlags3KHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO_TENSOR_ARM, VkMemoryDedicatedAllocateInfoTensorARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, VkMemoryMapPlacedInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT, VkOpaqueCaptureDescriptorDataCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_OPTICAL_FLOW_SESSION_CREATE_PRIVATE_DATA_INFO_NV, VkOpticalFlowSessionCreatePrivateDataInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_FLAGS_NV, VkPartitionedAccelerationStructureFlagsNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD, VkPhysicalDeviceAntiLagFeaturesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_ALLOCATION_ALIGNMENT_FEATURES_VALVE, VkPhysicalDeviceBufferDeviceAddressAllocationAlignmentFeaturesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_ALLOCATION_ALIGNMENT_PROPERTIES_VALVE, VkPhysicalDeviceBufferDeviceAddressAllocationAlignmentPropertiesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV, VkPhysicalDeviceClusterAccelerationStructureFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV, VkPhysicalDeviceClusterAccelerationStructurePropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_CULLING_SHADER_VRS_FEATURES_HUAWEI, VkPhysicalDeviceClusterCullingShaderVrsFeaturesHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMMAND_BUFFER_INHERITANCE_FEATURES_NV, VkPhysicalDeviceCommandBufferInheritanceFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_OCCUPANCY_PRIORITY_FEATURES_NV, VkPhysicalDeviceComputeOccupancyPriorityFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR, VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV, VkPhysicalDeviceCooperativeMatrix2FeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV, VkPhysicalDeviceCooperativeMatrix2PropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_CONVERSION_FEATURES_QCOM, VkPhysicalDeviceCooperativeMatrixConversionFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV, VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT, VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV, VkPhysicalDeviceCooperativeVectorFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_PROPERTIES_NV, VkPhysicalDeviceCooperativeVectorPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR, VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUBIC_CLAMP_FEATURES_QCOM, VkPhysicalDeviceCubicClampFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUBIC_WEIGHTS_FEATURES_QCOM, VkPhysicalDeviceCubicWeightsFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_RESOLVE_FEATURES_EXT, VkPhysicalDeviceCustomResolveFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM, VkPhysicalDeviceDataGraphFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_MODEL_FEATURES_QCOM, VkPhysicalDeviceDataGraphModelFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_FEATURES_ARM, VkPhysicalDeviceDataGraphNeuralAcceleratorStatisticsFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_OPTICAL_FLOW_FEATURES_ARM, VkPhysicalDeviceDataGraphOpticalFlowFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT, VkPhysicalDeviceDepthClampControlFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_TENSOR_FEATURES_ARM, VkPhysicalDeviceDescriptorBufferTensorFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_TENSOR_PROPERTIES_ARM, VkPhysicalDeviceDescriptorBufferTensorPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT, VkPhysicalDeviceDescriptorHeapFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT, VkPhysicalDeviceDescriptorHeapPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_TENSOR_PROPERTIES_ARM, VkPhysicalDeviceDescriptorHeapTensorPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_POOL_OVERALLOCATION_FEATURES_NV, VkPhysicalDeviceDescriptorPoolOverallocationFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR, VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT, VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT, VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES, VkPhysicalDeviceDynamicRenderingLocalReadFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ELAPSED_TIMER_QUERY_FEATURES_QCOM, VkPhysicalDeviceElapsedTimerQueryFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_FLAGS_FEATURES_KHR, VkPhysicalDeviceExtendedFlagsFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_SPARSE_ADDRESS_SPACE_FEATURES_NV, VkPhysicalDeviceExtendedSparseAddressSpaceFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_SPARSE_ADDRESS_SPACE_PROPERTIES_NV, VkPhysicalDeviceExtendedSparseAddressSpacePropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_COMPUTE_QUEUE_PROPERTIES_NV, VkPhysicalDeviceExternalComputeQueuePropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR, VkPhysicalDeviceFaultFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_PROPERTIES_KHR, VkPhysicalDeviceFaultPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FORMAT_PACK_FEATURES_ARM, VkPhysicalDeviceFormatPackFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_LAYERED_FEATURES_VALVE, VkPhysicalDeviceFragmentDensityMapLayeredFeaturesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_LAYERED_PROPERTIES_VALVE, VkPhysicalDeviceFragmentDensityMapLayeredPropertiesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAME_BOUNDARY_FEATURES_EXT, VkPhysicalDeviceFrameBoundaryFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GPA_FEATURES_AMD, VkPhysicalDeviceGpaFeaturesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GPA_PROPERTIES_2_AMD, VkPhysicalDeviceGpaProperties2AMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GPA_PROPERTIES_AMD, VkPhysicalDeviceGpaPropertiesAMD>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HDR_VIVID_FEATURES_HUAWEI, VkPhysicalDeviceHdrVividFeaturesHUAWEI>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ALIGNMENT_CONTROL_FEATURES_MESA, VkPhysicalDeviceImageAlignmentControlFeaturesMESA>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ALIGNMENT_CONTROL_PROPERTIES_MESA, VkPhysicalDeviceImageAlignmentControlPropertiesMESA>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_2_FEATURES_QCOM, VkPhysicalDeviceImageProcessing2FeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_2_PROPERTIES_QCOM, VkPhysicalDeviceImageProcessing2PropertiesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_3_FEATURES_QCOM, VkPhysicalDeviceImageProcessing3FeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_TILING_CONTROL_FEATURES_EXT, VkPhysicalDeviceImageTilingControlFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR, VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_VULKAN_PROPERTIES_KHR, VkPhysicalDeviceLayeredApiVulkanPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_DRIVER_PROPERTIES_MSFT, VkPhysicalDeviceLayeredDriverPropertiesMSFT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT, VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_PROPERTIES_EXT, VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_FEATURES_KHR, VkPhysicalDeviceMaintenance10FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_PROPERTIES_KHR, VkPhysicalDeviceMaintenance10PropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR, VkPhysicalDeviceMaintenance11FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES, VkPhysicalDeviceMaintenance6Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES, VkPhysicalDeviceMaintenance6Properties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR, VkPhysicalDeviceMaintenance7FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR, VkPhysicalDeviceMaintenance7PropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR, VkPhysicalDeviceMaintenance8FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR, VkPhysicalDeviceMaintenance9FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_PROPERTIES_KHR, VkPhysicalDeviceMaintenance9PropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT, VkPhysicalDeviceMapMemoryPlacedFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT, VkPhysicalDeviceMapMemoryPlacedPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTISAMPLED_RENDER_TO_SWAPCHAIN_FEATURES_EXT, VkPhysicalDeviceMultisampledRenderToSwapchainFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT, VkPhysicalDeviceNestedCommandBufferFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_PROPERTIES_EXT, VkPhysicalDeviceNestedCommandBufferPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_KHR, VkPhysicalDeviceOpacityMicromapFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_KHR, VkPhysicalDeviceOpacityMicromapPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV, VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_PROPERTIES_NV, VkPhysicalDevicePartitionedAccelerationStructurePropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PER_STAGE_DESCRIPTOR_SET_FEATURES_NV, VkPhysicalDevicePerStageDescriptorSetFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_COUNTERS_BY_REGION_FEATURES_ARM, VkPhysicalDevicePerformanceCountersByRegionFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_COUNTERS_BY_REGION_PROPERTIES_ARM, VkPhysicalDevicePerformanceCountersByRegionPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, VkPhysicalDevicePipelineBinaryFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR, VkPhysicalDevicePipelineBinaryPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CACHE_INCREMENTAL_MODE_FEATURES_SEC, VkPhysicalDevicePipelineCacheIncrementalModeFeaturesSEC>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_OPACITY_MICROMAP_FEATURES_ARM, VkPhysicalDevicePipelineOpacityMicromapFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, VkPhysicalDevicePresentId2FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_METERING_FEATURES_NV, VkPhysicalDevicePresentMeteringFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR, VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT, VkPhysicalDevicePresentTimingFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR, VkPhysicalDevicePresentWait2FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_RESTART_INDEX_FEATURES_EXT, VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_BASE_HANDLE_FEATURES_NV, VkPhysicalDevicePrivateDataBaseHandleFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_CONSTANT_BANK_FEATURES_NV, VkPhysicalDevicePushConstantBankFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_CONSTANT_BANK_PROPERTIES_NV, VkPhysicalDevicePushConstantBankPropertiesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_QUEUE_PERF_HINT_FEATURES_QCOM, VkPhysicalDeviceQueuePerfHintFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_QUEUE_PERF_HINT_PROPERTIES_QCOM, VkPhysicalDeviceQueuePerfHintPropertiesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAW_ACCESS_CHAINS_FEATURES_NV, VkPhysicalDeviceRawAccessChainsFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT, VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT, VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV, VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_VALIDATION_FEATURES_NV, VkPhysicalDeviceRayTracingValidationFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RELAXED_LINE_RASTERIZATION_FEATURES_IMG, VkPhysicalDeviceRelaxedLineRasterizationFeaturesIMG>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RENDER_PASS_STRIPED_FEATURES_ARM, VkPhysicalDeviceRenderPassStripedFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RENDER_PASS_STRIPED_PROPERTIES_ARM, VkPhysicalDeviceRenderPassStripedPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCHEDULING_CONTROLS_DISPATCH_PARAMETERS_PROPERTIES_ARM, VkPhysicalDeviceSchedulingControlsDispatchParametersPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCHEDULING_CONTROLS_FEATURES_ARM, VkPhysicalDeviceSchedulingControlsFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCHEDULING_CONTROLS_PROPERTIES_ARM, VkPhysicalDeviceSchedulingControlsPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_64_BIT_INDEXING_FEATURES_EXT, VkPhysicalDeviceShader64BitIndexingFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ABORT_FEATURES_KHR, VkPhysicalDeviceShaderAbortFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ABORT_PROPERTIES_KHR, VkPhysicalDeviceShaderAbortPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT16_VECTOR_FEATURES_NV, VkPhysicalDeviceShaderAtomicFloat16VectorFeaturesNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR, VkPhysicalDeviceShaderBfloat16FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CONSTANT_DATA_FEATURES_KHR, VkPhysicalDeviceShaderConstantDataFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES, VkPhysicalDeviceShaderExpectAssumeFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT, VkPhysicalDeviceShaderFloat8FeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES, VkPhysicalDeviceShaderFloatControls2Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR, VkPhysicalDeviceShaderFmaFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INSTRUMENTATION_FEATURES_ARM, VkPhysicalDeviceShaderInstrumentationFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INSTRUMENTATION_PROPERTIES_ARM, VkPhysicalDeviceShaderInstrumentationPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_FEATURES_EXT, VkPhysicalDeviceShaderLongVectorFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_LONG_VECTOR_PROPERTIES_EXT, VkPhysicalDeviceShaderLongVectorPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR, VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE, VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MULTIPLE_WAIT_QUEUES_FEATURES_QCOM, VkPhysicalDeviceShaderMultipleWaitQueuesFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MULTIPLE_WAIT_QUEUES_PROPERTIES_QCOM, VkPhysicalDeviceShaderMultipleWaitQueuesPropertiesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OCP_MICROSCALING_TYPES_FEATURES_EXT, VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR, VkPhysicalDeviceShaderQuadControlFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_RELAXED_EXTENDED_INSTRUCTION_FEATURES_KHR, VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT, VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_FEATURES_EXT, VkPhysicalDeviceShaderSplitBarrierFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SPLIT_BARRIER_PROPERTIES_EXT, VkPhysicalDeviceShaderSplitBarrierPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_PARTITIONED_FEATURES_EXT, VkPhysicalDeviceShaderSubgroupPartitionedFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES, VkPhysicalDeviceShaderSubgroupRotateFeatures>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNIFORM_BUFFER_UNSIZED_ARRAY_FEATURES_EXT, VkPhysicalDeviceShaderUniformBufferUnsizedArrayFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR, VkPhysicalDeviceShaderUntypedPointersFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM, VkPhysicalDeviceTensorFeaturesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_PROPERTIES_ARM, VkPhysicalDeviceTensorPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_3D_FEATURES_EXT, VkPhysicalDeviceTextureCompressionASTC3DFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_THROTTLE_HINT_FEATURES_SEC, VkPhysicalDeviceThrottleHintFeaturesSEC>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_MEMORY_HEAP_FEATURES_QCOM, VkPhysicalDeviceTileMemoryHeapFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_MEMORY_HEAP_PROPERTIES_QCOM, VkPhysicalDeviceTileMemoryHeapPropertiesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_SHADING_FEATURES_QCOM, VkPhysicalDeviceTileShadingFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_SHADING_PROPERTIES_QCOM, VkPhysicalDeviceTileShadingPropertiesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR, VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES, VkPhysicalDeviceVertexAttributeDivisorProperties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT, VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_DECODE_VP9_FEATURES_KHR, VkPhysicalDeviceVideoDecodeVP9FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR, VkPhysicalDeviceVideoEncodeAV1FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_FEEDBACK_2_FEATURES_KHR, VkPhysicalDeviceVideoEncodeFeedback2FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_INTRA_REFRESH_FEATURES_KHR, VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_QUANTIZATION_MAP_FEATURES_KHR, VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_RGB_CONVERSION_FEATURES_VALVE, VkPhysicalDeviceVideoEncodeRgbConversionFeaturesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR, VkPhysicalDeviceVideoMaintenance1FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_MAINTENANCE_2_FEATURES_KHR, VkPhysicalDeviceVideoMaintenance2FeaturesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, VkPhysicalDeviceVulkan14Features>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES, VkPhysicalDeviceVulkan14Properties>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_DEGAMMA_FEATURES_QCOM, VkPhysicalDeviceYcbcrDegammaFeaturesQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT, VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR, VkPipelineBinaryInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_DENSITY_MAP_LAYERED_CREATE_INFO_VALVE, VkPipelineFragmentDensityMapLayeredCreateInfoVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, VkPipelineLayoutCreateInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT, VkPipelineViewportDepthClampControlCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR, VkPresentId2KHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT, VkPresentTimingSurfaceCapabilitiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_PUSH_CONSTANT_BANK_INFO_NV, VkPushConstantBankInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUERY_LOW_LATENCY_SUPPORT_NV, VkQueryLowLatencySupportNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR, VkQueryPoolVideoEncodeFeedbackCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_PER_PARTITION_FEEDBACK_CREATE_INFO_KHR, VkQueryPoolVideoEncodePerPartitionFeedbackCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR, VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR, VkQueueFamilyOwnershipTransferPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV, VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_PERFORMANCE_COUNTERS_BY_REGION_BEGIN_INFO_ARM, VkRenderPassPerformanceCountersByRegionBeginInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDER_PASS_TILE_SHADING_CREATE_INFO_QCOM, VkRenderPassTileShadingCreateInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR, VkRenderingAttachmentFlagsInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO, VkRenderingAttachmentLocationInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO, VkRenderingInputAttachmentIndexInfo>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR, VkResolveImageModeInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_BLOCK_MATCH_WINDOW_CREATE_INFO_QCOM, VkSamplerBlockMatchWindowCreateInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_CUBIC_WEIGHTS_CREATE_INFO_QCOM, VkSamplerCubicWeightsCreateInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_INDEX_CREATE_INFO_EXT, VkSamplerCustomBorderColorIndexCreateInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_YCBCR_DEGAMMA_CREATE_INFO_QCOM, VkSamplerYcbcrConversionYcbcrDegammaCreateInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SET_PRESENT_CONFIG_NV, VkSetPresentConfigNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SHARED_PRESENT_SURFACE_CAPABILITIES_2_KHR, VkSharedPresentSurfaceCapabilities2KHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SUBSAMPLED_IMAGE_FORMAT_PROPERTIES_EXT, VkSubsampledImageFormatPropertiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR, VkSurfaceCapabilitiesPresentId2KHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR, VkSurfaceCapabilitiesPresentWait2KHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT, VkSwapchainCalibratedTimestampInfoEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_FLAGS_SURFACE_CAPABILITIES_EXT, VkSwapchainFlagsSurfaceCapabilitiesEXT>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV, VkSwapchainLatencyCreateInfoNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TENSOR_EXPLICIT_TILING_FORMAT_PROPERTIES_ARM, VkTensorExplicitTilingFormatPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TENSOR_FORMAT_PROPERTIES_ARM, VkTensorFormatPropertiesARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TENSOR_MEMORY_BARRIER_ARM, VkTensorMemoryBarrierARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TENSOR_ROLLING_BACKING_CREATE_INFO_ARM, VkTensorRollingBackingCreateInfoARM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_THROTTLE_HINT_SUBMIT_INFO_SEC, VkThrottleHintSubmitInfoSEC>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM, VkTileMemoryBindInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TILE_MEMORY_REQUIREMENTS_QCOM, VkTileMemoryRequirementsQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_TILE_MEMORY_SIZE_INFO_QCOM, VkTileMemorySizeInfoQCOM>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_GOP_REMAINING_FRAME_INFO_KHR, VkVideoEncodeAV1GopRemainingFrameInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUALITY_LEVEL_PROPERTIES_KHR, VkVideoEncodeAV1QualityLevelPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUANTIZATION_MAP_CAPABILITIES_KHR, VkVideoEncodeAV1QuantizationMapCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR, VkVideoEncodeAV1RateControlInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR, VkVideoEncodeAV1RateControlLayerInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_CAPABILITIES_KHR, VkVideoEncodeCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_FEEDBACK_2_CAPABILITIES_KHR, VkVideoEncodeFeedback2CapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_GOP_REMAINING_FRAME_INFO_KHR, VkVideoEncodeH264GopRemainingFrameInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_QUALITY_LEVEL_PROPERTIES_KHR, VkVideoEncodeH264QualityLevelPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_QUANTIZATION_MAP_CAPABILITIES_KHR, VkVideoEncodeH264QuantizationMapCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_INFO_KHR, VkVideoEncodeH264RateControlInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_RATE_CONTROL_LAYER_INFO_KHR, VkVideoEncodeH264RateControlLayerInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_FEEDBACK_INFO_KHR, VkVideoEncodeH264SessionParametersFeedbackInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR, VkVideoEncodeH264SessionParametersGetInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_GOP_REMAINING_FRAME_INFO_KHR, VkVideoEncodeH265GopRemainingFrameInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_QUALITY_LEVEL_PROPERTIES_KHR, VkVideoEncodeH265QualityLevelPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_QUANTIZATION_MAP_CAPABILITIES_KHR, VkVideoEncodeH265QuantizationMapCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_RATE_CONTROL_INFO_KHR, VkVideoEncodeH265RateControlInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_RATE_CONTROL_LAYER_INFO_KHR, VkVideoEncodeH265RateControlLayerInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_FEEDBACK_INFO_KHR, VkVideoEncodeH265SessionParametersFeedbackInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR, VkVideoEncodeH265SessionParametersGetInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_INTRA_REFRESH_CAPABILITIES_KHR, VkVideoEncodeIntraRefreshCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_INTRA_REFRESH_INFO_KHR, VkVideoEncodeIntraRefreshInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_PROFILE_RGB_CONVERSION_INFO_VALVE, VkVideoEncodeProfileRgbConversionInfoVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUALITY_LEVEL_INFO_KHR, VkVideoEncodeQualityLevelInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_CAPABILITIES_KHR, VkVideoEncodeQuantizationMapCapabilitiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_INFO_KHR, VkVideoEncodeQuantizationMapInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_QUANTIZATION_MAP_SESSION_PARAMETERS_CREATE_INFO_KHR, VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_RGB_CONVERSION_CAPABILITIES_VALVE, VkVideoEncodeRgbConversionCapabilitiesVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_INTRA_REFRESH_CREATE_INFO_KHR, VkVideoEncodeSessionIntraRefreshCreateInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_RGB_CONVERSION_CREATE_INFO_VALVE, VkVideoEncodeSessionRgbConversionCreateInfoVALVE>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_ENCODE_USAGE_INFO_KHR, VkVideoEncodeUsageInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_FORMAT_AV1_QUANTIZATION_MAP_PROPERTIES_KHR, VkVideoFormatAV1QuantizationMapPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_FORMAT_H265_QUANTIZATION_MAP_PROPERTIES_KHR, VkVideoFormatH265QuantizationMapPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_FORMAT_QUANTIZATION_MAP_PROPERTIES_KHR, VkVideoFormatQuantizationMapPropertiesKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_INLINE_QUERY_INFO_KHR, VkVideoInlineQueryInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_VIDEO_REFERENCE_INTRA_REFRESH_INFO_KHR, VkVideoReferenceIntraRefreshInfoKHR>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK, VkWriteDescriptorSetInlineUniformBlock>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_PARTITIONED_ACCELERATION_STRUCTURE_NV, VkWriteDescriptorSetPartitionedAccelerationStructureNV>,
  converters<VkStructureType::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM, VkWriteDescriptorSetTensorARM>,
};

static void default_fex_custom_repack_entry(VkBaseOutStructure& into, const guest_layout<VkBaseOutStructure>* from) {
  if (!from->data.pNext.get_pointer()) {
    into.pNext = nullptr;
    return;
  }
  auto typed_source = reinterpret_cast<const guest_layout<VkBaseOutStructure>*>(from->data.pNext.get_pointer());

  auto next_handler = next_handlers.find(static_cast<VkStructureType>(typed_source->data.sType.data));
  if (next_handler == next_handlers.end()) {
    fprintf(stderr, "ERROR: Unrecognized VkStructureType %u referenced by pNext\n", typed_source->data.sType.data);
    std::abort();
  }

  into.pNext = next_handler->second.first(typed_source);
}

template<typename T>
void default_fex_custom_repack_entry(host_layout<T>& into, const guest_layout<T>& from) {
  default_fex_custom_repack_entry(*(VkBaseOutStructure*)&into.data, reinterpret_cast<const guest_layout<VkBaseOutStructure>*>(&from));
}

static void default_fex_custom_repack_reverse(guest_layout<VkBaseOutStructure>& into, const VkBaseOutStructure* from) {
  auto pNextHost = from->pNext;
  if (!pNextHost) {
    return;
  }

  auto next_handler = next_handlers.find(static_cast<VkStructureType>(into.data.pNext.get_pointer()->data.sType.data));
  if (next_handler == next_handlers.end()) {
    fprintf(stderr, "ERROR: Unrecognized VkStructureType %u referenced by pNext when converting to guest\n", from->sType);
    std::abort();
  }
  next_handler->second.second((void*)into.data.pNext.get_pointer(), from->pNext);

  free(pNextHost);
}

// Default repacking functions that only traverses and repacks the pNext chain.
// If other members need to be repacked, use VULKAN_NONDEFAULT_CUSTOM_REPACK instead
#define VULKAN_DEFAULT_CUSTOM_REPACK(name)                                                             \
  void fex_custom_repack_entry(host_layout<name>& into, const guest_layout<name>& from) {              \
    default_fex_custom_repack_entry(reinterpret_cast<VkBaseOutStructure&>(into.data),                  \
                                    &reinterpret_cast<const guest_layout<VkBaseOutStructure>&>(from)); \
  }                                                                                                    \
                                                                                                       \
  bool fex_custom_repack_exit(guest_layout<name>& into, const host_layout<name>& from) {               \
    auto prev_next = into.data.pNext;                                                                  \
    default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into),     \
                                      &reinterpret_cast<const VkBaseOutStructure&>(from.data));        \
    into = to_guest(from);                                                                             \
    into.data.pNext = prev_next;                                                                       \
    return true;                                                                                       \
  }

// Guest input structs can be read-only, so their exit repackers only free the host pNext chain
#define VULKAN_INPUT_CUSTOM_REPACK(name)                                                               \
  void fex_custom_repack_entry(host_layout<name>& into, const guest_layout<name>& from) {              \
    default_fex_custom_repack_entry(reinterpret_cast<VkBaseOutStructure&>(into.data),                  \
                                    &reinterpret_cast<const guest_layout<VkBaseOutStructure>&>(from)); \
  }                                                                                                    \
                                                                                                       \
  bool fex_custom_repack_exit(guest_layout<name>&, const host_layout<name>& from) {                    \
    FreeHostChain(from.data.pNext);                                                                    \
    return true;                                                                                       \
  }

// Intentionally left empty. This macro doesn't automate anything, but it
// helps ensure we don't forget any Vulkan types in the list. The actual
// repacking functions are defined manually later
#define VULKAN_NONDEFAULT_CUSTOM_REPACK(name)

// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureBuildGeometryInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureBuildSizesInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureCaptureDescriptorDataInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureCreateInfo2KHR)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureDeviceAddressInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureGeometryAabbsDataKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureGeometryInstancesDataKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureGeometryKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureGeometryMicromapDataKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureGeometryMotionTrianglesDataNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureGeometryTrianglesDataKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureMemoryRequirementsInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureMotionInfoNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAccelerationStructureTrianglesOpacityMicromapEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureTrianglesOpacityMicromapKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkAccelerationStructureVersionInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkAcquireNextImageInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkAcquireProfilingLockInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkAmigoProfilingSubmitInfoSEC)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkAntiLagDataAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkAntiLagPresentationInfoAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkApplicationInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkAttachmentDescription2)
VULKAN_INPUT_CUSTOM_REPACK(VkAttachmentDescriptionStencilLayout)
VULKAN_INPUT_CUSTOM_REPACK(VkAttachmentFeedbackLoopInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkAttachmentReference2)
VULKAN_INPUT_CUSTOM_REPACK(VkAttachmentReferenceStencilLayout)
VULKAN_INPUT_CUSTOM_REPACK(VkAttachmentSampleCountInfoAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkBeginCustomResolveInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkBindAccelerationStructureMemoryInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkBindBufferMemoryDeviceGroupInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBindBufferMemoryInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBindDataGraphPipelineSessionMemoryInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkBindDescriptorBufferEmbeddedSamplersInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkBindDescriptorSetsInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBindHeapInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkBindImageMemoryDeviceGroupInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBindImageMemoryInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBindImageMemorySwapchainInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkBindImagePlaneMemoryInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBindIndexBuffer3InfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkBindMemoryStatus)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkBindSparseInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBindTensorMemoryInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkBindTransformFeedbackBuffer2InfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkBindVertexBuffer3InfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkBindVideoSessionMemoryInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkBlitImageCubicWeightsInfoQCOM)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkBlitImageInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferCaptureDescriptorDataInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferCopy2)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferDeviceAddressAlignmentAllocateInfoVALVE)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferDeviceAddressCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferDeviceAddressInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferImageCopy2)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferMemoryBarrier)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferMemoryBarrier2)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferMemoryRequirementsInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferOpaqueCaptureAddressCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferUsageFlags2CreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBufferViewCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkBuildPartitionedAccelerationStructureInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkCalibratedTimestampInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCheckpointData2NV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCheckpointDataNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkClusterAccelerationStructureClustersBottomLevelInputNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkClusterAccelerationStructureMoveObjectsInputNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkClusterAccelerationStructureTriangleClusterInputNV)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandBufferAllocateInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkCommandBufferBeginInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandBufferInheritanceConditionalRenderingInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCommandBufferInheritanceDescriptorHeapInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandBufferInheritanceInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandBufferInheritanceRenderingInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandBufferInheritanceRenderPassTransformInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandBufferInheritanceViewportScissorInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandBufferSubmitInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkCommandPoolCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkComputeOccupancyPriorityParametersNV)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkComputePipelineCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkComputePipelineIndirectBufferInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkConditionalRenderingBeginInfo2EXT)
VULKAN_INPUT_CUSTOM_REPACK(VkConditionalRenderingBeginInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkCooperativeMatrixFlexibleDimensionsPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkCooperativeMatrixProperties2EXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkCooperativeMatrixPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkCooperativeMatrixPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkCooperativeVectorPropertiesNV)
VULKAN_INPUT_CUSTOM_REPACK(VkCopyAccelerationStructureInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyAccelerationStructureToMemoryInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkCopyBufferInfo2)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkCopyBufferToImageInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkCopyCommandTransformInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkCopyDescriptorSet)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyDeviceMemoryImageInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyDeviceMemoryInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkCopyImageInfo2)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkCopyImageToBufferInfo2)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyImageToImageInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyImageToMemoryInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkCopyMemoryIndirectInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyMemoryToAccelerationStructureInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkCopyMemoryToImageIndirectInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkCopyMemoryToImageInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyMemoryToMicromapInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkCopyMicromapInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyMicromapToMemoryInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCopyTensorInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkCuFunctionCreateInfoNVX)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCuLaunchInfoNVX)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkCuModuleCreateInfoNVX)
VULKAN_INPUT_CUSTOM_REPACK(VkCuModuleTexturingModeCreateInfoNVX)
VULKAN_INPUT_CUSTOM_REPACK(VkCustomResolveCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphOpticalFlowImageFormatInfoARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDataGraphOpticalFlowImageFormatPropertiesARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineBuiltinModelCreateInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineCompilerControlCreateInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDataGraphPipelineConstantARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineConstantTensorSemiStructuredSparsityInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDataGraphPipelineCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineDispatchInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineIdentifierCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineNeuralStatisticsCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineOpticalFlowCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineOpticalFlowDispatchInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDataGraphPipelinePropertyQueryResultARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineResourceInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineResourceInfoImageLayoutARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDataGraphPipelineSessionBindPointRequirementARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineSessionBindPointRequirementsInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineSessionCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineSessionMemoryRequirementsInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineSessionNeuralStatisticsCreateInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDataGraphPipelineShaderModuleCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphPipelineSingleNodeConnectionARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDataGraphPipelineSingleNodeCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDataGraphProcessingEngineCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDebugMarkerMarkerInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDebugMarkerObjectNameInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDebugMarkerObjectTagInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDebugReportCallbackCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDebugUtilsLabelEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDebugUtilsMessengerCallbackDataEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDebugUtilsMessengerCreateInfoEXT)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDebugUtilsObjectNameInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDebugUtilsObjectTagInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDecompressMemoryInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDedicatedAllocationBufferCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkDedicatedAllocationImageCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkDedicatedAllocationMemoryAllocateInfoNV)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDependencyInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDepthBiasInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDepthBiasRepresentationInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorAddressInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorBufferBindingInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorBufferBindingPushDescriptorBufferHandleEXT)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDescriptorGetInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorGetTensorInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorPoolCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorPoolInlineUniformBlockCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorSetAllocateInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDescriptorSetAndBindingMappingEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorSetBindingReferenceVALVE)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorSetLayoutBindingFlagsCreateInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDescriptorSetLayoutCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDescriptorSetLayoutHostMappingInfoVALVE)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDescriptorSetLayoutSupport)
VULKAN_INPUT_CUSTOM_REPACK(VkDescriptorSetVariableDescriptorCountAllocateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDescriptorSetVariableDescriptorCountLayoutSupport)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDescriptorUpdateTemplateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceAddressBindingCallbackDataEXT)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDeviceBufferMemoryRequirements)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDeviceCreateInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceDeviceMemoryReportCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceDiagnosticsConfigCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceEventInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceFaultCountsEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceFaultDebugInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceFaultInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceFaultInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDeviceFaultShaderAbortMessageInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceGroupBindSparseInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceGroupCommandBufferBeginInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDeviceGroupDeviceCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceGroupPresentCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceGroupPresentInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceGroupRenderPassBeginInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceGroupSubmitInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceGroupSwapchainCreateInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDeviceImageMemoryRequirements)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceMemoryCopyKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceMemoryImageCopyKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkDeviceImageSubresourceInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceMemoryOpaqueCaptureAddressInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceMemoryOverallocationCreateInfoAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceMemoryReportCallbackDataEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDevicePipelineBinaryInternalCacheControlKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDevicePrivateDataCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceQueueCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceQueueGlobalPriorityCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceQueueInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkDeviceQueueShaderCoreControlCreateInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDeviceTensorMemoryRequirementsARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDirectDriverLoadingInfoLUNARG)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDirectDriverLoadingListLUNARG)
VULKAN_INPUT_CUSTOM_REPACK(VkDispatchIndirect2InfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDispatchParametersARM)
VULKAN_INPUT_CUSTOM_REPACK(VkDispatchTileInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkDisplayEventInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDisplayModeCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDisplayModeProperties2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDisplayModeStereoPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDisplayNativeHdrSurfaceCapabilitiesAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDisplayPlaneCapabilities2KHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDisplayPlaneInfo2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDisplayPlaneProperties2KHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDisplayPowerInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkDisplayPresentInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkDisplayProperties2KHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDisplaySurfaceCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDisplaySurfaceStereoCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkDrawIndirect2InfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkDrawIndirectCount2InfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDrmFormatModifierPropertiesList2EXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkDrmFormatModifierPropertiesListEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkEventCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkExportFenceCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkExportMemoryAllocateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkExportMemoryAllocateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkExportSemaphoreCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkExternalBufferProperties)
VULKAN_INPUT_CUSTOM_REPACK(VkExternalComputeQueueCreateInfoNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkExternalComputeQueueDataParamsNV)
VULKAN_INPUT_CUSTOM_REPACK(VkExternalComputeQueueDeviceCreateInfoNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkExternalFenceProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkExternalImageFormatProperties)
VULKAN_INPUT_CUSTOM_REPACK(VkExternalMemoryAcquireUnmodifiedEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkExternalMemoryBufferCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkExternalMemoryImageCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkExternalMemoryImageCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkExternalMemoryTensorCreateInfoARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkExternalSemaphoreProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkExternalTensorPropertiesARM)
VULKAN_INPUT_CUSTOM_REPACK(VkFenceCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkFenceGetFdInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkFilterCubicImageViewImageFormatPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkFormatProperties2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkFormatProperties3)
VULKAN_DEFAULT_CUSTOM_REPACK(VkFormatProperties4KHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkFragmentShadingRateAttachmentInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkFrameBoundaryEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkFrameBoundaryTensorsARM)
VULKAN_INPUT_CUSTOM_REPACK(VkFramebufferAttachmentImageInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkFramebufferAttachmentsCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkFramebufferCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkFramebufferMixedSamplesCombinationNV)
VULKAN_INPUT_CUSTOM_REPACK(VkGeneratedCommandsInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkGeneratedCommandsInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkGeneratedCommandsMemoryRequirementsInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkGeneratedCommandsMemoryRequirementsInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkGeneratedCommandsPipelineInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkGeneratedCommandsShaderInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkGeometryAABBNV)
VULKAN_INPUT_CUSTOM_REPACK(VkGeometryNV)
VULKAN_INPUT_CUSTOM_REPACK(VkGeometryTrianglesNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkGetLatencyMarkerInfoNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkGpaDeviceClockModeInfoAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkGpaDeviceGetClockInfoAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkGpaSampleBeginInfoAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkGpaSessionCreateInfoAMD)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkGraphicsPipelineCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkGraphicsPipelineLibraryCreateInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkGraphicsPipelineShaderGroupsCreateInfoNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkGraphicsShaderGroupCreateInfoNV)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkHdrVividDynamicMetadataHUAWEI)
VULKAN_INPUT_CUSTOM_REPACK(VkHeadlessSurfaceCreateInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkHostImageCopyDevicePerformanceQuery)
VULKAN_INPUT_CUSTOM_REPACK(VkHostImageLayoutTransitionInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkImageAlignmentControlCreateInfoMESA)
VULKAN_INPUT_CUSTOM_REPACK(VkImageBlit2)
VULKAN_INPUT_CUSTOM_REPACK(VkImageCaptureDescriptorDataInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageCompressionControlEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkImageCompressionPropertiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageCopy2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkImageCreateFlags2CreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkImageCreateInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkImageDescriptorInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkImageDrmFormatModifierExplicitCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageDrmFormatModifierListCreateInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkImageDrmFormatModifierPropertiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageFormatListCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkImageFormatProperties2)
VULKAN_INPUT_CUSTOM_REPACK(VkImageMemoryBarrier)
VULKAN_INPUT_CUSTOM_REPACK(VkImageMemoryBarrier2)
VULKAN_INPUT_CUSTOM_REPACK(VkImageMemoryRequirementsInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkImagePlaneMemoryRequirementsInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkImageResolve2)
VULKAN_INPUT_CUSTOM_REPACK(VkImageSparseMemoryRequirementsInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkImageStencilUsage2CreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkImageStencilUsageCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkImageSubresource2)
VULKAN_INPUT_CUSTOM_REPACK(VkImageSwapchainCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkImageTilingControlCreateInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkImageUsageFlags2CreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkImageToMemoryCopyEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkImageViewAddressPropertiesNVX)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewASTCDecodeModeEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewCaptureDescriptorDataInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewHandleInfoNVX)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewMinLodCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewSampleWeightCreateInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewSlicedCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewUsage2CreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkImageViewUsageCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkImportFenceFdInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkImportMemoryFdInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkImportMemoryHostPointerInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkImportSemaphoreFdInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkIndirectCommandsLayoutCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkIndirectCommandsLayoutPushDataTokenNV)
VULKAN_INPUT_CUSTOM_REPACK(VkIndirectCommandsLayoutTokenNV)
VULKAN_INPUT_CUSTOM_REPACK(VkIndirectExecutionSetPipelineInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkIndirectExecutionSetShaderInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkIndirectExecutionSetShaderLayoutInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkInitializePerformanceApiInfoINTEL)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkInstanceCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkLatencySleepInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkLatencySleepModeInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkLatencySubmissionPresentIdNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkLatencySurfaceCapabilitiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkLatencyTimingsFrameReportNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkLayerSettingsCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMappedMemoryRange)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryAllocateFlagsInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryAllocateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryBarrier)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryBarrier2)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryBarrierAccessFlags3KHR)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryDedicatedAllocateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryDedicatedAllocateInfoTensorARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkMemoryDedicatedRequirements)
VULKAN_DEFAULT_CUSTOM_REPACK(VkMemoryFdPropertiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryGetFdInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryGetRemoteAddressInfoNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkMemoryHostPointerPropertiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryMapInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkMemoryMapPlacedInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryMarkerInfoAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryOpaqueCaptureAddressAllocateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryPriorityAllocateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryRangeBarrierKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkMemoryRangeBarriersInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkMemoryRequirements2)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkMemoryToImageCopy)
VULKAN_INPUT_CUSTOM_REPACK(VkMemoryUnmapInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkMicromapBuildInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkMicromapBuildSizesInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMicromapCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMicromapVersionInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMultisampledRenderToSingleSampledInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkMultisamplePropertiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkMultiviewPerViewAttributesInfoNVX)
VULKAN_INPUT_CUSTOM_REPACK(VkMultiviewPerViewRenderAreasRenderPassBeginInfoQCOM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkMutableDescriptorTypeCreateInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkOpaqueCaptureDataCreateInfoEXT)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkOpaqueCaptureDescriptorDataCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkOpticalFlowExecuteInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkOpticalFlowImageFormatInfoNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkOpticalFlowImageFormatPropertiesNV)
VULKAN_INPUT_CUSTOM_REPACK(VkOpticalFlowSessionCreateInfoNV)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkOpticalFlowSessionCreatePrivateDataInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkOutOfBandQueueTypeInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPartitionedAccelerationStructureFlagsNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPartitionedAccelerationStructureInstancesInputNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPastPresentationTimingEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPastPresentationTimingInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPastPresentationTimingPropertiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPerfHintInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkPerformanceConfigurationAcquireInfoINTEL)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPerformanceCounterARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPerformanceCounterDescriptionARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPerformanceCounterDescriptionKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPerformanceCounterKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPerformanceMarkerInfoINTEL)
VULKAN_INPUT_CUSTOM_REPACK(VkPerformanceOverrideInfoINTEL)
VULKAN_INPUT_CUSTOM_REPACK(VkPerformanceQuerySubmitInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPerformanceStreamMarkerInfoINTEL)
VULKAN_INPUT_CUSTOM_REPACK(VkPerTileBeginInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkPerTileEndInfoQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevice16BitStorageFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevice4444FormatsFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevice8BitStorageFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceAccelerationStructureFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceAccelerationStructurePropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceAddressBindingReportFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceAmigoProfilingFeaturesSEC)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceAntiLagFeaturesAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceASTCDecodeFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceBorderColorSwizzleFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceBufferDeviceAddressAllocationAlignmentFeaturesVALVE)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceBufferDeviceAddressAllocationAlignmentPropertiesVALVE)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceBufferDeviceAddressFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceBufferDeviceAddressFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceClusterAccelerationStructureFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceClusterAccelerationStructurePropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceClusterCullingShaderFeaturesHUAWEI)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceClusterCullingShaderPropertiesHUAWEI)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceClusterCullingShaderVrsFeaturesHUAWEI)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCoherentMemoryFeaturesAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceColorWriteEnableFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCommandBufferInheritanceFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceComputeOccupancyPriorityFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceConditionalRenderingFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceConservativeRasterizationPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrix2FeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrix2PropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixConversionFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixFeaturesNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixInfo2EXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeMatrixPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeVectorFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCooperativeVectorPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCopyMemoryIndirectFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCopyMemoryIndirectPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCornerSampledImageFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCoverageReductionModeFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCubicClampFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCubicWeightsFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCustomBorderColorFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCustomBorderColorPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceCustomResolveFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDataGraphFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDataGraphModelFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDataGraphNeuralAcceleratorStatisticsFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDataGraphOpticalFlowFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDedicatedAllocationImageAliasingFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDepthBiasControlFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDepthClampControlFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDepthClampZeroOneFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDepthClipControlFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDepthClipEnableFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDepthStencilResolveProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorBufferDensityMapPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorBufferFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorBufferPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorBufferTensorFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorBufferTensorPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorHeapFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorHeapPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorHeapTensorPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorIndexingFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorIndexingProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorPoolOverallocationFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDescriptorSetHostMappingFeaturesVALVE)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDeviceGeneratedCommandsComputeFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDeviceGeneratedCommandsFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDeviceGeneratedCommandsPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDeviceMemoryReportFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDiagnosticsConfigFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDiscardRectanglePropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDriverProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDrmPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDynamicRenderingFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDynamicRenderingLocalReadFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceElapsedTimerQueryFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExclusiveScissorFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExtendedDynamicState2FeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExtendedDynamicState3PropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExtendedDynamicStateFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExtendedFlagsFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExtendedSparseAddressSpaceFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExtendedSparseAddressSpacePropertiesNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceExternalBufferInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExternalComputeQueuePropertiesNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceExternalFenceInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceExternalImageFormatInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExternalMemoryHostPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExternalMemoryRDMAFeaturesNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceExternalSemaphoreInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceExternalTensorInfoARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFaultFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFaultFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFaultPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFeatures2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFloatControlsProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFormatPackFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMap2FeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMap2PropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMapFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMapLayeredFeaturesVALVE)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMapLayeredPropertiesVALVE)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMapOffsetFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMapOffsetPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentDensityMapPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShaderBarycentricPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShadingRateEnumsFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShadingRateEnumsPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShadingRateFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShadingRateKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFragmentShadingRatePropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceFrameBoundaryFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceGlobalPriorityQueryFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceGpaFeaturesAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceGpaProperties2AMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceGpaPropertiesAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceGroupProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceHdrVividFeaturesHUAWEI)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceHostImageCopyFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceHostImageCopyProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceHostQueryResetFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceIDProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImage2DViewOf3DFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageAlignmentControlFeaturesMESA)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageAlignmentControlPropertiesMESA)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageCompressionControlFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceImageDrmFormatModifierInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceImageFormatInfo2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImagelessFramebufferFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageProcessing2FeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageProcessing2PropertiesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageProcessing3FeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageProcessingFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageProcessingPropertiesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageRobustnessFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageTilingControlFeaturesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceImageViewImageFormatInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceImageViewMinLodFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceIndexTypeUint8Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceInheritedViewportScissorFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceInlineUniformBlockFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceInlineUniformBlockProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceInvocationMaskFeaturesHUAWEI)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLayeredApiPropertiesKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLayeredApiPropertiesListKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLayeredApiVulkanPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLayeredDriverPropertiesMSFT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLegacyDitheringFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLegacyVertexAttributesPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLinearColorAttachmentFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLineRasterizationFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceLineRasterizationProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance10FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance10PropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance11FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance3Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance4Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance4Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance5Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance5Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance6Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance6Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance7FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance7PropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance8FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance9FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMaintenance9PropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMapMemoryPlacedFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMapMemoryPlacedPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMemoryBudgetPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMemoryDecompressionFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMemoryDecompressionPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMemoryPriorityFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMemoryProperties2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMeshShaderFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMeshShaderFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMeshShaderPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMeshShaderPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultiDrawFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultiDrawPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultisampledRenderToSingleSampledFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultisampledRenderToSwapchainFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultiviewFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultiviewPerViewAttributesPropertiesNVX)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultiviewPerViewRenderAreasFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultiviewPerViewViewportsFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMultiviewProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceNestedCommandBufferFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceNestedCommandBufferPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceOpacityMicromapFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceOpacityMicromapFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceOpacityMicromapPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceOpacityMicromapPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceOpticalFlowFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceOpticalFlowPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePartitionedAccelerationStructurePropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePCIBusInfoPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePerformanceCountersByRegionFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePerformanceCountersByRegionPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePerformanceQueryFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePerformanceQueryPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePerStageDescriptorSetFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineBinaryFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineBinaryPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineCacheIncrementalModeFeaturesSEC)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineCreationCacheControlFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineOpacityMicromapFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelinePropertiesFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineProtectedAccessFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineRobustnessFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePipelineRobustnessProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePointClippingProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentBarrierFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentId2FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentIdFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentMeteringFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentTimingFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentWait2FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePresentWaitFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePrivateDataBaseHandleFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePrivateDataFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceProperties2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceProtectedMemoryFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceProtectedMemoryProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceProvokingVertexFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceProvokingVertexPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePushConstantBankFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePushConstantBankPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDevicePushDescriptorProperties)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceQueueFamilyDataGraphProcessingEngineInfoARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceQueuePerfHintFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceQueuePerfHintPropertiesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRawAccessChainsFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayQueryFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingMotionBlurFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingPipelineFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingPipelinePropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRayTracingValidationFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRelaxedLineRasterizationFeaturesIMG)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRenderPassStripedFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRenderPassStripedPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRepresentativeFragmentTestFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRGBA10X6FormatsFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRobustness2FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceRobustness2PropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSampleLocationsPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSamplerFilterMinmaxProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSamplerYcbcrConversionFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceScalarBlockLayoutFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSchedulingControlsDispatchParametersPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSchedulingControlsFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSchedulingControlsPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShader64BitIndexingFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderAbortFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderAbortPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderAtomicFloat16VectorFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderAtomicInt64Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderBfloat16FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderClockFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderConstantDataFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderCoreBuiltinsFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderCoreProperties2AMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderCorePropertiesAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderCorePropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderDrawParametersFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderEarlyAndLateFragmentTestsFeaturesAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderExpectAssumeFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderFloat16Int8Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderFloat8FeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderFloatControls2Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderFmaFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderImageFootprintFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderInstrumentationFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderInstrumentationPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderIntegerDotProductFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderIntegerDotProductProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderIntegerFunctions2FeaturesINTEL)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderLongVectorFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderLongVectorPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderMultipleWaitQueuesFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderMultipleWaitQueuesPropertiesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderObjectFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderObjectPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderQuadControlFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderRelaxedExtendedInstructionFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSMBuiltinsFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSMBuiltinsPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSplitBarrierFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSplitBarrierPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSubgroupPartitionedFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSubgroupRotateFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderTerminateInvocationFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderTileImageFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderTileImagePropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderUniformBufferUnsizedArrayFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShaderUntypedPointersFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShadingRateImageFeaturesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceShadingRateImagePropertiesNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceSparseImageFormatInfo2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSubgroupProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSubgroupSizeControlFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSubgroupSizeControlProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSubpassMergeFeedbackFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSubpassShadingFeaturesHUAWEI)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSubpassShadingPropertiesHUAWEI)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceSurfaceInfo2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceSynchronization2Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTensorFeaturesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTensorPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTexelBufferAlignmentProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTextureCompressionASTC3DFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTextureCompressionASTCHDRFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceThrottleHintFeaturesSEC)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTileMemoryHeapFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTileMemoryHeapPropertiesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTilePropertiesFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTileShadingFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTileShadingPropertiesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTimelineSemaphoreFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTimelineSemaphoreProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceToolProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTransformFeedbackFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceTransformFeedbackPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceUniformBufferStandardLayoutFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVariablePointersFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVertexAttributeDivisorFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVertexAttributeDivisorProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoDecodeVP9FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoEncodeAV1FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoEncodeFeedback2FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoEncodeIntraRefreshFeaturesKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoEncodeQualityLevelInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoEncodeQuantizationMapFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoEncodeRgbConversionFeaturesVALVE)
VULKAN_INPUT_CUSTOM_REPACK(VkPhysicalDeviceVideoFormatInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoMaintenance1FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVideoMaintenance2FeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan11Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan11Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan12Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan12Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan13Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan13Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan14Features)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkan14Properties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceVulkanMemoryModelFeatures)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceYcbcrDegammaFeaturesQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceYcbcrImageArraysFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineBinaryCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineBinaryDataInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineBinaryHandlesInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineBinaryInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineBinaryKeyKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkPipelineCacheCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineColorBlendAdvancedStateCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineColorBlendStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineColorWriteCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineCompilerControlCreateInfoAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineCoverageModulationStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineCoverageReductionStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineCoverageToColorStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineCreateFlags2CreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineCreationFeedbackCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineDepthStencilStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineDiscardRectangleStateCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineDynamicStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineExecutableInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineExecutableInternalRepresentationKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineExecutablePropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineExecutableStatisticKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineFragmentDensityMapLayeredCreateInfoVALVE)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineFragmentShadingRateEnumStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineFragmentShadingRateStateCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineIndirectDeviceAddressInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineInputAssemblyStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineLayoutCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineLibraryCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineMultisampleStateCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelinePropertiesIdentifierEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRasterizationConservativeStateCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRasterizationDepthClipStateCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRasterizationLineStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRasterizationProvokingVertexStateCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRasterizationStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRasterizationStateRasterizationOrderAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRasterizationStateStreamCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRenderingCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRepresentativeFragmentTestStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineRobustnessCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineSampleLocationsStateCreateInfoEXT)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkPipelineShaderStageCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineShaderStageModuleIdentifierCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineShaderStageRequiredSubgroupSizeCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineTessellationDomainOriginStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineTessellationStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineVertexInputDivisorStateCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineVertexInputStateCreateInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineViewportCoarseSampleOrderStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineViewportDepthClampControlCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineViewportDepthClipControlCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineViewportExclusiveScissorStateCreateInfoNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPipelineViewportShadingRateImageStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineViewportStateCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineViewportSwizzleStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPipelineViewportWScalingStateCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkPresentId2KHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPresentIdKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPresentInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPresentRegionsKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPresentTimesInfoGOOGLE)
VULKAN_INPUT_CUSTOM_REPACK(VkPresentTimingInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPresentTimingsInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkPresentTimingSurfaceCapabilitiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkPresentWait2InfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkPrivateDataSlotCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkProtectedSubmitInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkPushConstantBankInfoNV)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkPushConstantsInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkPushDataInfoEXT)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkPushDescriptorSetInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkPushDescriptorSetWithTemplateInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkQueryLowLatencySupportNV)
VULKAN_INPUT_CUSTOM_REPACK(VkQueryPoolCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkQueryPoolPerformanceCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkQueryPoolPerformanceQueryCreateInfoINTEL)
VULKAN_INPUT_CUSTOM_REPACK(VkQueryPoolVideoEncodeFeedbackCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkQueryPoolVideoEncodePerPartitionFeedbackCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyCheckpointProperties2NV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyCheckpointPropertiesNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyDataGraphOpticalFlowPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyDataGraphProcessingEnginePropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyDataGraphPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyDataGraphTOSAPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyGlobalPriorityProperties)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyOwnershipTransferPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyProperties2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyQueryResultStatusPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkQueueFamilyVideoPropertiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkRayTracingPipelineCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkRayTracingPipelineCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkRayTracingPipelineInterfaceCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkRayTracingShaderGroupCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkRayTracingShaderGroupCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkReleaseCapturedPipelineDataInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkReleaseSwapchainImagesInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingAreaInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingAttachmentFlagsInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingAttachmentInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingAttachmentLocationInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingEndInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingFragmentDensityMapAttachmentInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingFragmentShadingRateAttachmentInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkRenderingInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderingInputAttachmentIndexInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassAttachmentBeginInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkRenderPassBeginInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkRenderPassCreateInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkRenderPassCreateInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassCreationControlEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassCreationFeedbackCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassFragmentDensityMapCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassFragmentDensityMapOffsetEndInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassInputAttachmentAspectCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassMultiviewCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassPerformanceCountersByRegionBeginInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkRenderPassSampleLocationsBeginInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkRenderPassStripeBeginInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassStripeInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkRenderPassStripeSubmitInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassSubpassFeedbackCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassTileShadingCreateInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkRenderPassTransformBeginInfoQCOM)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkResolveImageInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkResolveImageModeInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkResourceDescriptorInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSampleLocationsInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerBlockMatchWindowCreateInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerBorderColorComponentMappingCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerCaptureDescriptorDataInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerCubicWeightsCreateInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerCustomBorderColorCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerCustomBorderColorIndexCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerReductionModeCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerYcbcrConversionCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSamplerYcbcrConversionImageFormatProperties)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerYcbcrConversionInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSamplerYcbcrConversionYcbcrDegammaCreateInfoQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkSemaphoreCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSemaphoreGetFdInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkSemaphoreSignalInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSemaphoreSubmitInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSemaphoreTypeCreateInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSemaphoreWaitInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSetDescriptorBufferOffsetsInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSetLatencyMarkerInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkSetPresentConfigNV)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkShaderCreateInfoEXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkShaderDescriptorSetAndBindingMappingInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkShaderInstrumentationCreateInfoARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkShaderInstrumentationMetricDescriptionARM)
VULKAN_INPUT_CUSTOM_REPACK(VkShaderModuleCreateInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkShaderModuleIdentifierEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkShaderModuleValidationCacheCreateInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSharedPresentSurfaceCapabilities2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSharedPresentSurfaceCapabilitiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSparseImageFormatProperties2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSparseImageMemoryRequirements2)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkSubmitInfo)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkSubmitInfo2)
VULKAN_INPUT_CUSTOM_REPACK(VkSubpassBeginInfo)
VULKAN_INPUT_CUSTOM_REPACK(VkSubpassDependency2)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkSubpassDescription2)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkSubpassDescriptionDepthStencilResolve)
VULKAN_INPUT_CUSTOM_REPACK(VkSubpassEndInfo)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSubpassResolvePerformanceQueryEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSubpassShadingPipelineCreateInfoHUAWEI)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSubresourceHostMemcpySize)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSubresourceLayout2)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSubsampledImageFormatPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfaceCapabilities2EXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfaceCapabilities2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfaceCapabilitiesPresentBarrierNV)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfaceCapabilitiesPresentId2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfaceCapabilitiesPresentWait2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfaceFormat2KHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfacePresentModeCompatibilityKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkSurfacePresentModeKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfacePresentScalingCapabilitiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSurfaceProtectedCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainCalibratedTimestampInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainCounterCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainDisplayNativeHdrCreateInfoAMD)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSwapchainFlagsSurfaceCapabilitiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainLatencyCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainPresentBarrierCreateInfoNV)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainPresentFenceInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainPresentModeInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainPresentModesCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkSwapchainPresentScalingCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkSwapchainTimeDomainPropertiesEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkSwapchainTimingPropertiesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkTensorCaptureDescriptorDataInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkTensorCopyARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkTensorCreateInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkTensorDependencyInfoARM)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkTensorDescriptionARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkTensorExplicitTilingFormatPropertiesARM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkTensorFormatPropertiesARM)
VULKAN_INPUT_CUSTOM_REPACK(VkTensorMemoryBarrierARM)
VULKAN_INPUT_CUSTOM_REPACK(VkTensorMemoryRequirementsInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkTensorRollingBackingCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkTensorViewCaptureDescriptorDataInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkTensorViewCreateInfoARM)
VULKAN_INPUT_CUSTOM_REPACK(VkTexelBufferDescriptorInfoEXT)
VULKAN_DEFAULT_CUSTOM_REPACK(VkTextureLODGatherFormatPropertiesAMD)
VULKAN_INPUT_CUSTOM_REPACK(VkThrottleHintSubmitInfoSEC)
VULKAN_INPUT_CUSTOM_REPACK(VkTileMemoryBindInfoQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkTileMemoryRequirementsQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkTileMemorySizeInfoQCOM)
VULKAN_DEFAULT_CUSTOM_REPACK(VkTilePropertiesQCOM)
VULKAN_INPUT_CUSTOM_REPACK(VkTimelineSemaphoreSubmitInfo)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkValidationCacheCreateInfoEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkValidationFeaturesEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkValidationFlagsEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkVertexInputAttributeDescription2EXT)
VULKAN_INPUT_CUSTOM_REPACK(VkVertexInputBindingDescription2EXT)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoBeginCodingInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoCodingControlInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeAV1CapabilitiesKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeAV1DpbSlotInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeAV1InlineSessionParametersInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeAV1ProfileInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeAV1SessionParametersCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeCapabilitiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeH264CapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeH264DpbSlotInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeH264PictureInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeH264ProfileInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeH264SessionParametersAddInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeH264SessionParametersCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeH265CapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeH265DpbSlotInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeH265PictureInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeH265ProfileInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeH265SessionParametersAddInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeH265SessionParametersCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeUsageInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoDecodeVP9CapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoDecodeVP9ProfileInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeAV1CapabilitiesKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeAV1DpbSlotInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeAV1GopRemainingFrameInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeAV1ProfileInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeAV1QualityLevelPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeAV1QuantizationMapCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeAV1RateControlInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeAV1RateControlLayerInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeAV1SessionCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeAV1SessionParametersCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeCapabilitiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeFeedback2CapabilitiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH264CapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH264DpbSlotInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH264GopRemainingFrameInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH264ProfileInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH264QualityLevelPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH264QuantizationMapCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH264RateControlInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH264RateControlLayerInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH264SessionCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH264SessionParametersFeedbackInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH264SessionParametersGetInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH265CapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH265DpbSlotInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH265GopRemainingFrameInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH265ProfileInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH265QualityLevelPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH265QuantizationMapCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH265RateControlInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH265RateControlLayerInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH265SessionCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeH265SessionParametersFeedbackInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeH265SessionParametersGetInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeIntraRefreshCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeIntraRefreshInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeProfileRgbConversionInfoVALVE)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeQualityLevelInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeQualityLevelPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeQuantizationMapCapabilitiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeQuantizationMapInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeQuantizationMapSessionParametersCreateInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeRateControlInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeRateControlLayerInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeRgbConversionCapabilitiesVALVE)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeSessionIntraRefreshCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoEncodeSessionParametersFeedbackInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeSessionParametersGetInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeSessionRgbConversionCreateInfoVALVE)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEncodeUsageInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoEndCodingInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoFormatAV1QuantizationMapPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoFormatH265QuantizationMapPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoFormatPropertiesKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoFormatQuantizationMapPropertiesKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoInlineQueryInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoPictureResourceInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoProfileInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoProfileListInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoReferenceIntraRefreshInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoReferenceSlotInfoKHR)
// VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoSessionCreateInfoKHR)
VULKAN_DEFAULT_CUSTOM_REPACK(VkVideoSessionMemoryRequirementsKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoSessionParametersCreateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkVideoSessionParametersUpdateInfoKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkWaylandSurfaceCreateInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkWriteDescriptorSet)
VULKAN_INPUT_CUSTOM_REPACK(VkWriteDescriptorSetAccelerationStructureKHR)
VULKAN_INPUT_CUSTOM_REPACK(VkWriteDescriptorSetAccelerationStructureNV)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkWriteDescriptorSetInlineUniformBlock)
VULKAN_INPUT_CUSTOM_REPACK(VkWriteDescriptorSetPartitionedAccelerationStructureNV)
VULKAN_INPUT_CUSTOM_REPACK(VkWriteDescriptorSetTensorARM)
VULKAN_INPUT_CUSTOM_REPACK(VkWriteIndirectExecutionSetPipelineEXT)
VULKAN_INPUT_CUSTOM_REPACK(VkWriteIndirectExecutionSetShaderEXT)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkXcbSurfaceCreateInfoKHR)
VULKAN_NONDEFAULT_CUSTOM_REPACK(VkXlibSurfaceCreateInfoKHR)


void fex_custom_repack_entry(host_layout<VkInstanceCreateInfo>& into, const guest_layout<VkInstanceCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);

  if (from.data.pApplicationInfo.get_pointer()) {
    auto HostApplicationInfo = new host_layout<VkApplicationInfo> {*from.data.pApplicationInfo.get_pointer()};
    fex_apply_custom_repacking_entry(*HostApplicationInfo, *from.data.pApplicationInfo.get_pointer());
    into.data.pApplicationInfo = &HostApplicationInfo->data;
  } else {
    into.data.pApplicationInfo = nullptr;
  }

  auto extension_count = from.data.enabledExtensionCount.data;
  into.data.ppEnabledExtensionNames = RepackStructArray<false>(extension_count, from.data.ppEnabledExtensionNames).data();

  auto layer_count = from.data.enabledLayerCount.data;
  into.data.ppEnabledLayerNames = RepackStructArray<false>(layer_count, from.data.ppEnabledLayerNames).data();
}

bool fex_custom_repack_exit(guest_layout<VkInstanceCreateInfo>& into, const host_layout<VkInstanceCreateInfo>& from) {
  delete from.data.pApplicationInfo;
  delete[] from.data.ppEnabledExtensionNames;
  delete[] from.data.ppEnabledLayerNames;
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkMemoryToImageCopyEXT>& into, const guest_layout<VkMemoryToImageCopyEXT>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pHostPointer = from.data.pHostPointer.get_pointer();
}

bool fex_custom_repack_exit(guest_layout<VkMemoryToImageCopyEXT>& into, const host_layout<VkMemoryToImageCopyEXT>& from) {
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDescriptorSetLayoutCreateInfo>& into, const guest_layout<VkDescriptorSetLayoutCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pBindings = RepackStructArray(from.data.bindingCount.data, from.data.pBindings).data();
}

bool fex_custom_repack_exit(guest_layout<VkDescriptorSetLayoutCreateInfo>& into, const host_layout<VkDescriptorSetLayoutCreateInfo>& from) {
  delete[] from.data.pBindings;
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkRenderPassCreateInfo>& into, const guest_layout<VkRenderPassCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pSubpasses = RepackStructArray(from.data.subpassCount.data, from.data.pSubpasses).data();
}

bool fex_custom_repack_exit(guest_layout<VkRenderPassCreateInfo>& into, const host_layout<VkRenderPassCreateInfo>& from) {
  delete[] from.data.pSubpasses;
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkRenderPassCreateInfo2>& into, const guest_layout<VkRenderPassCreateInfo2>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pAttachments = RepackStructArray(from.data.attachmentCount.data, from.data.pAttachments).data();
  into.data.pSubpasses = RepackStructArray(from.data.subpassCount.data, from.data.pSubpasses).data();
  into.data.pDependencies = RepackStructArray(from.data.dependencyCount.data, from.data.pDependencies).data();
}

bool fex_custom_repack_exit(guest_layout<VkRenderPassCreateInfo2>& into, const host_layout<VkRenderPassCreateInfo2>& from) {
  DeleteRepackedStructArray(from.data.attachmentCount, from.data.pAttachments, into.data.pAttachments);
  DeleteRepackedStructArray(from.data.subpassCount, from.data.pSubpasses, into.data.pSubpasses);
  DeleteRepackedStructArray(from.data.dependencyCount, from.data.pDependencies, into.data.pDependencies);
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkSubpassDescription2>& into, const guest_layout<VkSubpassDescription2>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pInputAttachments = RepackStructArray(from.data.inputAttachmentCount.data, from.data.pInputAttachments).data();
  into.data.pColorAttachments = RepackStructArray(from.data.colorAttachmentCount.data, from.data.pColorAttachments).data();
  into.data.pResolveAttachments = RepackStructArray(from.data.colorAttachmentCount.data, from.data.pResolveAttachments).data();

  if (from.data.pDepthStencilAttachment.data == 0) {
    into.data.pDepthStencilAttachment = nullptr;
  } else {
    into.data.pDepthStencilAttachment = new VkAttachmentReference2;
    auto in_data = host_layout<VkAttachmentReference2> {*from.data.pDepthStencilAttachment.get_pointer()};
    fex_apply_custom_repacking_entry(in_data, *from.data.pDepthStencilAttachment.get_pointer());
    memcpy((void*)into.data.pDepthStencilAttachment, &in_data.data, sizeof(VkAttachmentReference2));
  }
}

bool fex_custom_repack_exit(guest_layout<VkSubpassDescription2>& into, const host_layout<VkSubpassDescription2>& from) {
  DeleteRepackedStructArray(from.data.inputAttachmentCount, from.data.pInputAttachments, into.data.pInputAttachments);
  DeleteRepackedStructArray(from.data.colorAttachmentCount, from.data.pColorAttachments, into.data.pColorAttachments);
  DeleteRepackedStructArray(from.data.colorAttachmentCount, from.data.pResolveAttachments, into.data.pResolveAttachments);
  if (from.data.pDepthStencilAttachment) {
    ReleaseRepackedInput(*into.data.pDepthStencilAttachment.get_pointer(), *from.data.pDepthStencilAttachment);
    delete from.data.pDepthStencilAttachment;
  }
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkRenderingInfo>& into, const guest_layout<VkRenderingInfo>& from) {
  default_fex_custom_repack_entry(into, from);

  into.data.pColorAttachments = RepackStructArray(from.data.colorAttachmentCount.data, from.data.pColorAttachments).data();

  if (from.data.pDepthAttachment.get_pointer() == nullptr) {
    into.data.pDepthAttachment = nullptr;
  } else {
    into.data.pDepthAttachment = new VkRenderingAttachmentInfo;
    auto in_data = host_layout<VkRenderingAttachmentInfo> {*from.data.pDepthAttachment.get_pointer()};
    fex_apply_custom_repacking_entry(in_data, *from.data.pDepthAttachment.get_pointer());
    memcpy((void*)into.data.pDepthAttachment, &in_data.data, sizeof(VkRenderingAttachmentInfo));
  }

  if (from.data.pStencilAttachment.get_pointer() == nullptr) {
    into.data.pStencilAttachment = nullptr;
  } else {
    into.data.pStencilAttachment = new VkRenderingAttachmentInfo;
    auto in_data = host_layout<VkRenderingAttachmentInfo> {*from.data.pStencilAttachment.get_pointer()};
    fex_apply_custom_repacking_entry(in_data, *from.data.pStencilAttachment.get_pointer());
    memcpy((void*)into.data.pStencilAttachment, &in_data.data, sizeof(VkRenderingAttachmentInfo));
  }
}

bool fex_custom_repack_exit(guest_layout<VkRenderingInfo>& into, const host_layout<VkRenderingInfo>& from) {
  DeleteRepackedStructArray(from.data.colorAttachmentCount, from.data.pColorAttachments, into.data.pColorAttachments);
  if (from.data.pDepthAttachment) {
    ReleaseRepackedInput(*into.data.pDepthAttachment.get_pointer(), *from.data.pDepthAttachment);
    delete from.data.pDepthAttachment;
  }
  if (from.data.pStencilAttachment) {
    ReleaseRepackedInput(*into.data.pStencilAttachment.get_pointer(), *from.data.pStencilAttachment);
    delete from.data.pStencilAttachment;
  }
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDescriptorGetInfoEXT>& into, const guest_layout<VkDescriptorGetInfoEXT>& from) {
  default_fex_custom_repack_entry(into, from);

  switch (into.data.type) {
  case VK_DESCRIPTOR_TYPE_SAMPLER:
  case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
  case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
  case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
  case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
    // VkSampler* or VkDescriptorImageInfo*. Handle by zero-extending
    guest_layout<VkSampler*> guest_data;
    memcpy(&guest_data, from.data.data.union_storage, sizeof(guest_data));
    into.data.data.pSampler = host_layout<VkSampler*> {guest_data}.data;
    break;
  }

  case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
  case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
  case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
  case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
    // VkDescriptorAddressInfoEXT*. Repacking required
    guest_layout<VkDescriptorAddressInfoEXT*> guest_ptr;
    memcpy(&guest_ptr, from.data.data.union_storage, sizeof(guest_ptr));
    auto child_mem = (char*)aligned_alloc(alignof(host_layout<VkDescriptorAddressInfoEXT>), sizeof(host_layout<VkDescriptorAddressInfoEXT>));
    auto child = new (child_mem) host_layout<VkDescriptorAddressInfoEXT> {*guest_ptr.get_pointer()};

    default_fex_custom_repack_entry(*child, *guest_ptr.get_pointer());
    into.data.data.pUniformBuffer = &child->data;
    break;
  }

  case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
  case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_NV: {
    // Copy unmodified
    static_assert(sizeof(guest_layout<VkDeviceAddress>) == sizeof(uint64_t));
    memcpy(&into.data.data.accelerationStructure, &from.data.data, sizeof(uint64_t));
  }

  case VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM:
  case VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM:
  case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
  case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
  case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
  case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
  default: fprintf(stderr, "ERROR: Invalid descriptor type used in VkDescriptorGetInfoEXT"); std::abort();
  }
}

bool fex_custom_repack_exit(guest_layout<VkDescriptorGetInfoEXT>& into, const host_layout<VkDescriptorGetInfoEXT>& from) {
  switch (from.data.type) {
  case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
  case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
  case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
  case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    // Delete storage allocated on entry
    free((void*)from.data.data.pUniformBuffer);

  default:
    // Nothing to do for the rest
    break;
  }
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkCopyMemoryToImageInfoEXT>& into, const guest_layout<VkCopyMemoryToImageInfoEXT>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pRegions = RepackStructArray(from.data.regionCount.data, from.data.pRegions).data();
}

bool fex_custom_repack_exit(guest_layout<VkCopyMemoryToImageInfoEXT>& into, const host_layout<VkCopyMemoryToImageInfoEXT>& from) {
  DeleteRepackedStructArray(from.data.regionCount, from.data.pRegions, into.data.pRegions);
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDependencyInfo>& into, const guest_layout<VkDependencyInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pMemoryBarriers = RepackStructArray(from.data.memoryBarrierCount.data, from.data.pMemoryBarriers).data();
  into.data.pImageMemoryBarriers = RepackStructArray(from.data.imageMemoryBarrierCount.data, from.data.pImageMemoryBarriers).data();
  into.data.pBufferMemoryBarriers = RepackStructArray(from.data.bufferMemoryBarrierCount.data, from.data.pBufferMemoryBarriers).data();
}

bool fex_custom_repack_exit(guest_layout<VkDependencyInfo>& into, const host_layout<VkDependencyInfo>& from) {
  DeleteRepackedStructArray(from.data.memoryBarrierCount, from.data.pMemoryBarriers, into.data.pMemoryBarriers);
  DeleteRepackedStructArray(from.data.imageMemoryBarrierCount, from.data.pImageMemoryBarriers, into.data.pImageMemoryBarriers);
  DeleteRepackedStructArray(from.data.bufferMemoryBarrierCount, from.data.pBufferMemoryBarriers, into.data.pBufferMemoryBarriers);
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDescriptorUpdateTemplateCreateInfo>& into,
                             const guest_layout<VkDescriptorUpdateTemplateCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pDescriptorUpdateEntries = RepackStructArray(from.data.descriptorUpdateEntryCount.data, from.data.pDescriptorUpdateEntries).data();
}

bool fex_custom_repack_exit(guest_layout<VkDescriptorUpdateTemplateCreateInfo>& into, const host_layout<VkDescriptorUpdateTemplateCreateInfo>& from) {
  DeleteRepackedStructArray(from.data.descriptorUpdateEntryCount, from.data.pDescriptorUpdateEntries, into.data.pDescriptorUpdateEntries);
  return true;
}

void fex_custom_repack_entry(host_layout<VkSubmitInfo>& into, const guest_layout<VkSubmitInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pCommandBuffers = RepackStructArray<false>(from.data.commandBufferCount.data, from.data.pCommandBuffers).data();
}

bool fex_custom_repack_exit(guest_layout<VkSubmitInfo>& into, const host_layout<VkSubmitInfo>& from) {
  delete[] from.data.pCommandBuffers;
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkCommandBufferBeginInfo>& into, const guest_layout<VkCommandBufferBeginInfo>& from) {
  default_fex_custom_repack_entry(into, from);

  into.data.pInheritanceInfo = RepackOptionalStruct(from.data.pInheritanceInfo);
}

bool fex_custom_repack_exit(guest_layout<VkCommandBufferBeginInfo>& into, const host_layout<VkCommandBufferBeginInfo>& from) {
  DeleteRepackedOptionalStruct(from.data.pInheritanceInfo, into.data.pInheritanceInfo);
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkPipelineCacheCreateInfo>& into, const guest_layout<VkPipelineCacheCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);

  // Same underlying layout, so there's nothing to do
  into.data.pInitialData = from.data.pInitialData.get_pointer();
}

bool fex_custom_repack_exit(guest_layout<VkPipelineCacheCreateInfo>& into, const host_layout<VkPipelineCacheCreateInfo>& from) {
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkRenderPassBeginInfo>& into, const guest_layout<VkRenderPassBeginInfo>& from) {
  default_fex_custom_repack_entry(into, from);

  // Same underlying layout, so there's nothing to do
  into.data.pClearValues = reinterpret_cast<const VkClearValue*>(from.data.pClearValues.get_pointer());
}

bool fex_custom_repack_exit(guest_layout<VkRenderPassBeginInfo>& into, const host_layout<VkRenderPassBeginInfo>& from) {
  FreeHostChain(from.data.pNext);
  return true;
}
#define VULKAN_REGIONS_CUSTOM_REPACK(name)                                                         \
  void fex_custom_repack_entry(host_layout<name>& into, const guest_layout<name>& from) {          \
    default_fex_custom_repack_entry(into, from);                                                   \
    into.data.pRegions = RepackStructArray(from.data.regionCount.data, from.data.pRegions).data(); \
  }                                                                                                \
                                                                                                   \
  bool fex_custom_repack_exit(guest_layout<name>& into, const host_layout<name>& from) {           \
    DeleteRepackedStructArray(from.data.regionCount, from.data.pRegions, into.data.pRegions);      \
    FreeHostChain(from.data.pNext);                                                                \
    return true;                                                                                   \
  }

VULKAN_REGIONS_CUSTOM_REPACK(VkCopyBufferInfo2)
VULKAN_REGIONS_CUSTOM_REPACK(VkCopyImageInfo2)
VULKAN_REGIONS_CUSTOM_REPACK(VkCopyBufferToImageInfo2)
VULKAN_REGIONS_CUSTOM_REPACK(VkCopyImageToBufferInfo2)
VULKAN_REGIONS_CUSTOM_REPACK(VkBlitImageInfo2)
VULKAN_REGIONS_CUSTOM_REPACK(VkResolveImageInfo2)
#undef VULKAN_REGIONS_CUSTOM_REPACK

#define VULKAN_CREATE_INFO_CUSTOM_REPACK(name)                                            \
  void fex_custom_repack_entry(host_layout<name>& into, const guest_layout<name>& from) { \
    default_fex_custom_repack_entry(into, from);                                         \
    into.data.pCreateInfo = RepackOptionalStruct(from.data.pCreateInfo);                 \
  }                                                                                      \
                                                                                         \
  bool fex_custom_repack_exit(guest_layout<name>& into, const host_layout<name>& from) { \
    DeleteRepackedOptionalStruct(from.data.pCreateInfo, into.data.pCreateInfo);         \
    FreeHostChain(from.data.pNext);                                                      \
    return true;                                                                         \
  }

VULKAN_CREATE_INFO_CUSTOM_REPACK(VkDeviceBufferMemoryRequirements)
VULKAN_CREATE_INFO_CUSTOM_REPACK(VkDeviceImageMemoryRequirements)
#undef VULKAN_CREATE_INFO_CUSTOM_REPACK

void fex_custom_repack_entry(host_layout<VkSubmitInfo2>& into, const guest_layout<VkSubmitInfo2>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pWaitSemaphoreInfos = RepackStructArray(from.data.waitSemaphoreInfoCount.data, from.data.pWaitSemaphoreInfos).data();
  into.data.pCommandBufferInfos = RepackStructArray(from.data.commandBufferInfoCount.data, from.data.pCommandBufferInfos).data();
  into.data.pSignalSemaphoreInfos = RepackStructArray(from.data.signalSemaphoreInfoCount.data, from.data.pSignalSemaphoreInfos).data();
}

bool fex_custom_repack_exit(guest_layout<VkSubmitInfo2>& into, const host_layout<VkSubmitInfo2>& from) {
  DeleteRepackedStructArray(from.data.waitSemaphoreInfoCount, from.data.pWaitSemaphoreInfos, into.data.pWaitSemaphoreInfos);
  DeleteRepackedStructArray(from.data.commandBufferInfoCount, from.data.pCommandBufferInfos, into.data.pCommandBufferInfos);
  DeleteRepackedStructArray(from.data.signalSemaphoreInfoCount, from.data.pSignalSemaphoreInfos, into.data.pSignalSemaphoreInfos);
  FreeHostChain(from.data.pNext);
  return true;
}

static bool UsesImageInfo(VkDescriptorType type) {
  switch (type) {
  case VK_DESCRIPTOR_TYPE_SAMPLER:
  case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
  case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
  case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
  case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
  case VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM:
  case VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM: return true;
  default: return false;
  }
}

// VkDescriptorImageInfo is 20 bytes on i386 and 24 bytes on the host, so arrays of them need repacking
void fex_custom_repack_entry(host_layout<VkWriteDescriptorSet>& into, const guest_layout<VkWriteDescriptorSet>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pImageInfo = nullptr;
  if (UsesImageInfo(into.data.descriptorType)) {
    into.data.pImageInfo = RepackStructArray(from.data.descriptorCount.data, from.data.pImageInfo).data();
  }
}

bool fex_custom_repack_exit(guest_layout<VkWriteDescriptorSet>& into, const host_layout<VkWriteDescriptorSet>& from) {
  delete[] from.data.pImageInfo;
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkComputePipelineCreateInfo>& into, const guest_layout<VkComputePipelineCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  host_layout<VkPipelineShaderStageCreateInfo> stage {from.data.stage};
  fex_apply_custom_repacking_entry(stage, from.data.stage);
  into.data.stage = stage.data;
}

bool fex_custom_repack_exit(guest_layout<VkComputePipelineCreateInfo>& into, const host_layout<VkComputePipelineCreateInfo>& from) {
  fex_apply_custom_repacking_exit(into.data.stage, to_host_layout(from.data.stage));
  FreeHostChain(from.data.pNext);
  return true;
}

// VkSpecializationMapEntry::size is a size_t, so both structs have a different layout on i386
struct GuestSpecializationMapEntry {
  uint32_t constantID;
  uint32_t offset;
  uint32_t size;
};

struct GuestSpecializationInfo {
  uint32_t mapEntryCount;
  uint32_t pMapEntries;
  uint32_t dataSize;
  uint32_t pData;
};

void fex_custom_repack_entry(host_layout<VkPipelineShaderStageCreateInfo>& into, const guest_layout<VkPipelineShaderStageCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pSpecializationInfo = nullptr;
  auto guest = reinterpret_cast<const GuestSpecializationInfo*>(uintptr_t {from.data.pSpecializationInfo.data});
  if (!guest) {
    return;
  }
  auto guest_entries = reinterpret_cast<const GuestSpecializationMapEntry*>(uintptr_t {guest->pMapEntries});
  auto entries = new VkSpecializationMapEntry[guest->mapEntryCount];
  for (uint32_t i = 0; i < guest->mapEntryCount; ++i) {
    entries[i] = {guest_entries[i].constantID, guest_entries[i].offset, guest_entries[i].size};
  }
  into.data.pSpecializationInfo =
    new VkSpecializationInfo {guest->mapEntryCount, entries, guest->dataSize, reinterpret_cast<const void*>(uintptr_t {guest->pData})};
}

bool fex_custom_repack_exit(guest_layout<VkPipelineShaderStageCreateInfo>& into, const host_layout<VkPipelineShaderStageCreateInfo>& from) {
  if (auto info = from.data.pSpecializationInfo) {
    delete[] info->pMapEntries;
    delete info;
  }
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkGraphicsPipelineCreateInfo>& into, const guest_layout<VkGraphicsPipelineCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pStages = RepackStructArray(from.data.stageCount.data, from.data.pStages).data();
  into.data.pVertexInputState = RepackOptionalStruct(from.data.pVertexInputState);
  into.data.pInputAssemblyState = RepackOptionalStruct(from.data.pInputAssemblyState);
  into.data.pTessellationState = RepackOptionalStruct(from.data.pTessellationState);
  into.data.pViewportState = RepackOptionalStruct(from.data.pViewportState);
  into.data.pRasterizationState = RepackOptionalStruct(from.data.pRasterizationState);
  into.data.pMultisampleState = RepackOptionalStruct(from.data.pMultisampleState);
  into.data.pDepthStencilState = RepackOptionalStruct(from.data.pDepthStencilState);
  into.data.pColorBlendState = RepackOptionalStruct(from.data.pColorBlendState);
  into.data.pDynamicState = RepackOptionalStruct(from.data.pDynamicState);
}

bool fex_custom_repack_exit(guest_layout<VkGraphicsPipelineCreateInfo>& into, const host_layout<VkGraphicsPipelineCreateInfo>& from) {
  DeleteRepackedStructArray(from.data.pStages ? from.data.stageCount : 0, from.data.pStages, into.data.pStages);
  DeleteRepackedOptionalStruct(from.data.pVertexInputState, into.data.pVertexInputState);
  DeleteRepackedOptionalStruct(from.data.pInputAssemblyState, into.data.pInputAssemblyState);
  DeleteRepackedOptionalStruct(from.data.pTessellationState, into.data.pTessellationState);
  DeleteRepackedOptionalStruct(from.data.pViewportState, into.data.pViewportState);
  DeleteRepackedOptionalStruct(from.data.pRasterizationState, into.data.pRasterizationState);
  DeleteRepackedOptionalStruct(from.data.pMultisampleState, into.data.pMultisampleState);
  DeleteRepackedOptionalStruct(from.data.pDepthStencilState, into.data.pDepthStencilState);
  DeleteRepackedOptionalStruct(from.data.pColorBlendState, into.data.pColorBlendState);
  DeleteRepackedOptionalStruct(from.data.pDynamicState, into.data.pDynamicState);
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDeviceCreateInfo>& into, const guest_layout<VkDeviceCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pQueueCreateInfos = RepackStructArray(from.data.queueCreateInfoCount.data, from.data.pQueueCreateInfos).data();
  into.data.ppEnabledLayerNames = RepackStructArray<false>(from.data.enabledLayerCount.data, from.data.ppEnabledLayerNames).data();
  into.data.ppEnabledExtensionNames = RepackStructArray<false>(from.data.enabledExtensionCount.data, from.data.ppEnabledExtensionNames).data();
}

bool fex_custom_repack_exit(guest_layout<VkDeviceCreateInfo>& into, const host_layout<VkDeviceCreateInfo>& from) {
  DeleteRepackedStructArray(from.data.pQueueCreateInfos ? from.data.queueCreateInfoCount : 0, from.data.pQueueCreateInfos,
                            into.data.pQueueCreateInfos);
  delete[] from.data.ppEnabledExtensionNames;
  delete[] from.data.ppEnabledLayerNames;
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDeviceGroupDeviceCreateInfo>& into, const guest_layout<VkDeviceGroupDeviceCreateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pPhysicalDevices = RepackStructArray<false>(from.data.physicalDeviceCount.data, from.data.pPhysicalDevices).data();
}

bool fex_custom_repack_exit(guest_layout<VkDeviceGroupDeviceCreateInfo>&, const host_layout<VkDeviceGroupDeviceCreateInfo>&) {
  return true;
}

void fex_custom_repack_entry(host_layout<VkDebugUtilsObjectNameInfoEXT>& into, const guest_layout<VkDebugUtilsObjectNameInfoEXT>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.objectHandle = HostObjectHandle32(into.data.objectType, into.data.objectHandle);
}

bool fex_custom_repack_exit(guest_layout<VkDebugUtilsObjectNameInfoEXT>&, const host_layout<VkDebugUtilsObjectNameInfoEXT>& from) {
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDeviceImageSubresourceInfo>& into, const guest_layout<VkDeviceImageSubresourceInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pCreateInfo = RepackOptionalStruct(from.data.pCreateInfo);
  into.data.pSubresource = RepackOptionalStruct(from.data.pSubresource);
}

bool fex_custom_repack_exit(guest_layout<VkDeviceImageSubresourceInfo>& into, const host_layout<VkDeviceImageSubresourceInfo>& from) {
  DeleteRepackedOptionalStruct(from.data.pCreateInfo, into.data.pCreateInfo);
  DeleteRepackedOptionalStruct(from.data.pSubresource, into.data.pSubresource);
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkPushConstantsInfo>& into, const guest_layout<VkPushConstantsInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pValues = reinterpret_cast<const void*>(uintptr_t {from.data.pValues.data});
}

bool fex_custom_repack_exit(guest_layout<VkPushConstantsInfo>& into, const host_layout<VkPushConstantsInfo>& from) {
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkPushDescriptorSetInfo>& into, const guest_layout<VkPushDescriptorSetInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pDescriptorWrites = RepackStructArray(from.data.descriptorWriteCount.data, from.data.pDescriptorWrites).data();
}

bool fex_custom_repack_exit(guest_layout<VkPushDescriptorSetInfo>& into, const host_layout<VkPushDescriptorSetInfo>& from) {
  DeleteRepackedStructArray(from.data.descriptorWriteCount, from.data.pDescriptorWrites, into.data.pDescriptorWrites);
  FreeHostChain(from.data.pNext);
  return true;
}

// The template defines the data layout with explicit offsets, and descriptor infos have the same member offsets on i386
void fex_custom_repack_entry(host_layout<VkPushDescriptorSetWithTemplateInfo>& into, const guest_layout<VkPushDescriptorSetWithTemplateInfo>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pData = reinterpret_cast<const void*>(uintptr_t {from.data.pData.data});
}

bool fex_custom_repack_exit(guest_layout<VkPushDescriptorSetWithTemplateInfo>& into, const host_layout<VkPushDescriptorSetWithTemplateInfo>& from) {
  FreeHostChain(from.data.pNext);
  return true;
}

void fex_custom_repack_entry(host_layout<VkDeviceFaultShaderAbortMessageInfoKHR>& into, const guest_layout<VkDeviceFaultShaderAbortMessageInfoKHR>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pMessageData = reinterpret_cast<decltype(into.data.pMessageData)>(uintptr_t {from.data.pMessageData.data});
}

bool fex_custom_repack_exit(guest_layout<VkDeviceFaultShaderAbortMessageInfoKHR>& into, const host_layout<VkDeviceFaultShaderAbortMessageInfoKHR>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pMessageData = into.data.pMessageData;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pMessageData = prev_pMessageData;
  return true;
}

void fex_custom_repack_entry(host_layout<VkFrameBoundaryEXT>& into, const guest_layout<VkFrameBoundaryEXT>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pTag = reinterpret_cast<decltype(into.data.pTag)>(uintptr_t {from.data.pTag.data});
}

bool fex_custom_repack_exit(guest_layout<VkFrameBoundaryEXT>& into, const host_layout<VkFrameBoundaryEXT>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pTag = into.data.pTag;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pTag = prev_pTag;
  return true;
}

void fex_custom_repack_entry(host_layout<VkHdrVividDynamicMetadataHUAWEI>& into, const guest_layout<VkHdrVividDynamicMetadataHUAWEI>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pDynamicMetadata = reinterpret_cast<decltype(into.data.pDynamicMetadata)>(uintptr_t {from.data.pDynamicMetadata.data});
}

bool fex_custom_repack_exit(guest_layout<VkHdrVividDynamicMetadataHUAWEI>& into, const host_layout<VkHdrVividDynamicMetadataHUAWEI>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pDynamicMetadata = into.data.pDynamicMetadata;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pDynamicMetadata = prev_pDynamicMetadata;
  return true;
}

void fex_custom_repack_entry(host_layout<VkImportMemoryHostPointerInfoEXT>& into, const guest_layout<VkImportMemoryHostPointerInfoEXT>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pHostPointer = reinterpret_cast<decltype(into.data.pHostPointer)>(uintptr_t {from.data.pHostPointer.data});
}

bool fex_custom_repack_exit(guest_layout<VkImportMemoryHostPointerInfoEXT>& into, const host_layout<VkImportMemoryHostPointerInfoEXT>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pHostPointer = into.data.pHostPointer;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pHostPointer = prev_pHostPointer;
  return true;
}

void fex_custom_repack_entry(host_layout<VkMemoryMapPlacedInfoEXT>& into, const guest_layout<VkMemoryMapPlacedInfoEXT>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pPlacedAddress = reinterpret_cast<decltype(into.data.pPlacedAddress)>(uintptr_t {from.data.pPlacedAddress.data});
}

bool fex_custom_repack_exit(guest_layout<VkMemoryMapPlacedInfoEXT>& into, const host_layout<VkMemoryMapPlacedInfoEXT>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pPlacedAddress = into.data.pPlacedAddress;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pPlacedAddress = prev_pPlacedAddress;
  return true;
}

void fex_custom_repack_entry(host_layout<VkOpaqueCaptureDescriptorDataCreateInfoEXT>& into, const guest_layout<VkOpaqueCaptureDescriptorDataCreateInfoEXT>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.opaqueCaptureDescriptorData = reinterpret_cast<decltype(into.data.opaqueCaptureDescriptorData)>(uintptr_t {from.data.opaqueCaptureDescriptorData.data});
}

bool fex_custom_repack_exit(guest_layout<VkOpaqueCaptureDescriptorDataCreateInfoEXT>& into, const host_layout<VkOpaqueCaptureDescriptorDataCreateInfoEXT>& from) {
  auto prev_next = into.data.pNext;
  auto prev_opaqueCaptureDescriptorData = into.data.opaqueCaptureDescriptorData;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.opaqueCaptureDescriptorData = prev_opaqueCaptureDescriptorData;
  return true;
}

void fex_custom_repack_entry(host_layout<VkOpticalFlowSessionCreatePrivateDataInfoNV>& into, const guest_layout<VkOpticalFlowSessionCreatePrivateDataInfoNV>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pPrivateData = reinterpret_cast<decltype(into.data.pPrivateData)>(uintptr_t {from.data.pPrivateData.data});
}

bool fex_custom_repack_exit(guest_layout<VkOpticalFlowSessionCreatePrivateDataInfoNV>& into, const host_layout<VkOpticalFlowSessionCreatePrivateDataInfoNV>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pPrivateData = into.data.pPrivateData;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pPrivateData = prev_pPrivateData;
  return true;
}

void fex_custom_repack_entry(host_layout<VkQueryLowLatencySupportNV>& into, const guest_layout<VkQueryLowLatencySupportNV>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pQueriedLowLatencyData = reinterpret_cast<decltype(into.data.pQueriedLowLatencyData)>(uintptr_t {from.data.pQueriedLowLatencyData.data});
}

bool fex_custom_repack_exit(guest_layout<VkQueryLowLatencySupportNV>& into, const host_layout<VkQueryLowLatencySupportNV>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pQueriedLowLatencyData = into.data.pQueriedLowLatencyData;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pQueriedLowLatencyData = prev_pQueriedLowLatencyData;
  return true;
}

void fex_custom_repack_entry(host_layout<VkWriteDescriptorSetInlineUniformBlock>& into, const guest_layout<VkWriteDescriptorSetInlineUniformBlock>& from) {
  default_fex_custom_repack_entry(into, from);
  into.data.pData = reinterpret_cast<decltype(into.data.pData)>(uintptr_t {from.data.pData.data});
}

bool fex_custom_repack_exit(guest_layout<VkWriteDescriptorSetInlineUniformBlock>& into, const host_layout<VkWriteDescriptorSetInlineUniformBlock>& from) {
  auto prev_next = into.data.pNext;
  auto prev_pData = into.data.pData;
  default_fex_custom_repack_reverse(*reinterpret_cast<guest_layout<VkBaseOutStructure>*>(&into), &reinterpret_cast<const VkBaseOutStructure&>(from.data));
  into = to_guest(from);
  into.data.pNext = prev_next;
  into.data.pData = prev_pData;
  return true;
}

// Two-call output arrays of extensible structs: sType/pNext come from the guest, results go back to it.
template<typename T, typename Call>
static auto CallWithOutputArray(uint32_t* count, guest_layout<T*>& guest_array, Call&& call) {
  if (!guest_array.get_pointer()) {
    return call(static_cast<T*>(nullptr));
  }
  const uint32_t capacity = *count;
  auto host = RepackStructArray(capacity, guest_array);
  T empty {};
  T* host_ptr = capacity ? host.data() : &empty;
  auto finish = [&] {
    const uint32_t written = std::min(capacity, *count);
    for (uint32_t i = 0; i < capacity; ++i) {
      if (i < written) {
        fex_apply_custom_repacking_exit(guest_array.get_pointer()[i], to_host_layout(host.data()[i]));
      } else {
        FreeHostChain(host.data()[i].pNext);
      }
    }
    delete[] host.data();
  };
  if constexpr (std::is_void_v<decltype(call(host_ptr))>) {
    call(host_ptr);
    finish();
  } else {
    auto ret = call(host_ptr);
    finish();
    return ret;
  }
}

// Host entry points of the functions below, filled when the guest looks a function up: the loader
// doesn't export extension functions, and a device-level pointer skips the loader's dispatch. Functions
// taking a VkDevice don't keep one, since a device-level pointer is only valid for its own device.
#define HOST32_FN(name) static PFN_##name Host32_##name
HOST32_FN(vkCmdExecuteCommands);
HOST32_FN(vkCmdPushDescriptorSet);
HOST32_FN(vkCmdPushDescriptorSetKHR);
HOST32_FN(vkCmdPipelineBarrier);
HOST32_FN(vkCmdWaitEvents);
HOST32_FN(vkCmdWaitEvents2);
HOST32_FN(vkCmdWaitEvents2KHR);
HOST32_FN(vkGetPhysicalDeviceQueueFamilyProperties2);
HOST32_FN(vkGetPhysicalDeviceQueueFamilyProperties2KHR);
HOST32_FN(vkGetPhysicalDeviceSurfaceFormats2KHR);
HOST32_FN(vkGetPhysicalDeviceToolProperties);
HOST32_FN(vkGetPhysicalDeviceToolPropertiesEXT);
HOST32_FN(vkQueueSubmit2);
HOST32_FN(vkQueueSubmit2KHR);
HOST32_FN(vkEnumerateDeviceExtensionProperties);
HOST32_FN(vkEnumeratePhysicalDeviceGroups);
HOST32_FN(vkEnumeratePhysicalDeviceGroupsKHR);
#undef HOST32_FN

template<typename Fn>
static Fn Host32(Fn& resolved, Fn exported) {
  auto fn = std::atomic_ref(resolved).load(std::memory_order_relaxed);
  return fn ? fn : exported;
}

template<typename Fn>
static Fn Host32(Fn exported, VkDevice device, const char* name) {
  return exported ? exported : reinterpret_cast<Fn>(LDR_PTR(vkGetDeviceProcAddr)(device, name));
}

static VkResult BindBufferMemory2(PFN_vkBindBufferMemory2 fn, VkDevice device, uint32_t count, guest_layout<const VkBindBufferMemoryInfo*> infos) {
  auto host = RepackStructArray(count, infos);
  auto ret = fn(device, count, host.data());
  DeleteRepackedArray(host, infos);
  return ret;
}

VkResult fexfn_impl_libvulkan_vkBindBufferMemory2(VkDevice device, uint32_t count, guest_layout<const VkBindBufferMemoryInfo*> infos) {
  return BindBufferMemory2(Host32(LDR_PTR(vkBindBufferMemory2), device, "vkBindBufferMemory2"), device, count, infos);
}

VkResult fexfn_impl_libvulkan_vkBindBufferMemory2KHR(VkDevice device, uint32_t count, guest_layout<const VkBindBufferMemoryInfo*> infos) {
  return BindBufferMemory2(Host32(LDR_PTR(vkBindBufferMemory2KHR), device, "vkBindBufferMemory2KHR"), device,
                           count, infos);
}

static VkResult BindImageMemory2(PFN_vkBindImageMemory2 fn, VkDevice device, uint32_t count, guest_layout<const VkBindImageMemoryInfo*> infos) {
  auto host = RepackStructArray(count, infos);
  auto ret = fn(device, count, host.data());
  DeleteRepackedArray(host, infos);
  return ret;
}

VkResult fexfn_impl_libvulkan_vkBindImageMemory2(VkDevice device, uint32_t count, guest_layout<const VkBindImageMemoryInfo*> infos) {
  return BindImageMemory2(Host32(LDR_PTR(vkBindImageMemory2), device, "vkBindImageMemory2"), device, count, infos);
}

VkResult fexfn_impl_libvulkan_vkBindImageMemory2KHR(VkDevice device, uint32_t count, guest_layout<const VkBindImageMemoryInfo*> infos) {
  return BindImageMemory2(Host32(LDR_PTR(vkBindImageMemory2KHR), device, "vkBindImageMemory2KHR"), device, count,
                          infos);
}

void fexfn_impl_libvulkan_vkCmdExecuteCommands(VkCommandBuffer cmd, uint32_t count, guest_layout<const VkCommandBuffer*> buffers) {
  auto host = RepackStructArray<false>(count, buffers);
  Host32(Host32_vkCmdExecuteCommands, LDR_PTR(vkCmdExecuteCommands))(cmd, count, host.data());
  delete[] host.data();
}

static void CmdPushDescriptorSet(PFN_vkCmdPushDescriptorSet fn, VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkPipelineLayout layout,
                                 uint32_t set, uint32_t count, guest_layout<const VkWriteDescriptorSet*> writes) {
  auto host = RepackStructArray(count, writes);
  fn(cmd, bind_point, layout, set, count, host.data());
  DeleteRepackedArray(host, writes);
}

void fexfn_impl_libvulkan_vkCmdPushDescriptorSet(VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkPipelineLayout layout, uint32_t set,
                                                 uint32_t count, guest_layout<const VkWriteDescriptorSet*> writes) {
  CmdPushDescriptorSet(Host32(Host32_vkCmdPushDescriptorSet, LDR_PTR(vkCmdPushDescriptorSet)), cmd, bind_point, layout, set, count, writes);
}

void fexfn_impl_libvulkan_vkCmdPushDescriptorSetKHR(VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkPipelineLayout layout, uint32_t set,
                                                    uint32_t count, guest_layout<const VkWriteDescriptorSet*> writes) {
  CmdPushDescriptorSet(Host32(Host32_vkCmdPushDescriptorSetKHR, LDR_PTR(vkCmdPushDescriptorSetKHR)), cmd, bind_point, layout, set, count, writes);
}

void fexfn_impl_libvulkan_vkCmdPipelineBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags flags,
                                               uint32_t memory_count, guest_layout<const VkMemoryBarrier*> memory, uint32_t buffer_count,
                                               guest_layout<const VkBufferMemoryBarrier*> buffer, uint32_t image_count,
                                               guest_layout<const VkImageMemoryBarrier*> image) {
  auto host_memory = RepackStructArray(memory_count, memory);
  auto host_buffer = RepackStructArray(buffer_count, buffer);
  auto host_image = RepackStructArray(image_count, image);
  Host32(Host32_vkCmdPipelineBarrier, LDR_PTR(vkCmdPipelineBarrier))(cmd, src, dst, flags, memory_count, host_memory.data(), buffer_count,
                                                                     host_buffer.data(), image_count, host_image.data());
  DeleteRepackedArray(host_memory, memory);
  DeleteRepackedArray(host_buffer, buffer);
  DeleteRepackedArray(host_image, image);
}

void fexfn_impl_libvulkan_vkCmdWaitEvents(VkCommandBuffer cmd, uint32_t event_count, const VkEvent* events, VkPipelineStageFlags src,
                                          VkPipelineStageFlags dst, uint32_t memory_count, guest_layout<const VkMemoryBarrier*> memory,
                                          uint32_t buffer_count, guest_layout<const VkBufferMemoryBarrier*> buffer, uint32_t image_count,
                                          guest_layout<const VkImageMemoryBarrier*> image) {
  auto host_memory = RepackStructArray(memory_count, memory);
  auto host_buffer = RepackStructArray(buffer_count, buffer);
  auto host_image = RepackStructArray(image_count, image);
  Host32(Host32_vkCmdWaitEvents, LDR_PTR(vkCmdWaitEvents))(cmd, event_count, events, src, dst, memory_count, host_memory.data(), buffer_count,
                                                           host_buffer.data(), image_count, host_image.data());
  DeleteRepackedArray(host_memory, memory);
  DeleteRepackedArray(host_buffer, buffer);
  DeleteRepackedArray(host_image, image);
}

static void CmdWaitEvents2(PFN_vkCmdWaitEvents2 fn, VkCommandBuffer cmd, uint32_t count, const VkEvent* events,
                           guest_layout<const VkDependencyInfo*> infos) {
  auto host = RepackStructArray(count, infos);
  fn(cmd, count, events, host.data());
  DeleteRepackedArray(host, infos);
}

void fexfn_impl_libvulkan_vkCmdWaitEvents2(VkCommandBuffer cmd, uint32_t count, const VkEvent* events, guest_layout<const VkDependencyInfo*> infos) {
  CmdWaitEvents2(Host32(Host32_vkCmdWaitEvents2, LDR_PTR(vkCmdWaitEvents2)), cmd, count, events, infos);
}

void fexfn_impl_libvulkan_vkCmdWaitEvents2KHR(VkCommandBuffer cmd, uint32_t count, const VkEvent* events, guest_layout<const VkDependencyInfo*> infos) {
  CmdWaitEvents2(Host32(Host32_vkCmdWaitEvents2KHR, LDR_PTR(vkCmdWaitEvents2KHR)), cmd, count, events, infos);
}

VkResult fexfn_impl_libvulkan_vkCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                       guest_layout<const VkComputePipelineCreateInfo*> infos, const VkAllocationCallbacks*,
                                                       VkPipeline* pipelines) {
  auto host = RepackStructArray(count, infos);
  auto fn = Host32(LDR_PTR(vkCreateComputePipelines), device, "vkCreateComputePipelines");
  auto ret = fn(device, cache, count, host.data(), nullptr, pipelines);
  DeleteRepackedArray(host, infos);
  return ret;
}

VkResult fexfn_impl_libvulkan_vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                        guest_layout<const VkGraphicsPipelineCreateInfo*> infos, const VkAllocationCallbacks*,
                                                        VkPipeline* pipelines) {
  auto host = RepackStructArray(count, infos);
  auto fn = Host32(LDR_PTR(vkCreateGraphicsPipelines), device, "vkCreateGraphicsPipelines");
  auto ret = fn(device, cache, count, host.data(), nullptr, pipelines);
  DeleteRepackedArray(host, infos);
  return ret;
}

static VkResult GetCalibratedTimestamps(PFN_vkGetCalibratedTimestampsKHR fn, VkDevice device, uint32_t count,
                                        guest_layout<const VkCalibratedTimestampInfoKHR*> infos, uint64_t* timestamps, uint64_t* deviation) {
  auto host = RepackStructArray(count, infos);
  auto ret = fn(device, count, host.data(), timestamps, deviation);
  DeleteRepackedArray(host, infos);
  return ret;
}

VkResult fexfn_impl_libvulkan_vkGetCalibratedTimestampsKHR(VkDevice device, uint32_t count, guest_layout<const VkCalibratedTimestampInfoKHR*> infos,
                                                           uint64_t* timestamps, uint64_t* deviation) {
  return GetCalibratedTimestamps(Host32(LDR_PTR(vkGetCalibratedTimestampsKHR), device, "vkGetCalibratedTimestampsKHR"),
                                 device, count, infos, timestamps, deviation);
}

VkResult fexfn_impl_libvulkan_vkGetCalibratedTimestampsEXT(VkDevice device, uint32_t count, guest_layout<const VkCalibratedTimestampInfoKHR*> infos,
                                                           uint64_t* timestamps, uint64_t* deviation) {
  return GetCalibratedTimestamps(Host32(LDR_PTR(vkGetCalibratedTimestampsEXT), device, "vkGetCalibratedTimestampsEXT"),
                                 device, count, infos, timestamps, deviation);
}

static void GetPhysicalDeviceQueueFamilyProperties2(PFN_vkGetPhysicalDeviceQueueFamilyProperties2 fn, VkPhysicalDevice physical_device,
                                                    uint32_t* count, guest_layout<VkQueueFamilyProperties2*> props) {
  CallWithOutputArray(count, props, [&](VkQueueFamilyProperties2* host) { fn(physical_device, count, host); });
}

void fexfn_impl_libvulkan_vkGetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physical_device, uint32_t* count,
                                                                    guest_layout<VkQueueFamilyProperties2*> props) {
  GetPhysicalDeviceQueueFamilyProperties2(
    Host32(Host32_vkGetPhysicalDeviceQueueFamilyProperties2, LDR_PTR(vkGetPhysicalDeviceQueueFamilyProperties2)), physical_device, count, props);
}

void fexfn_impl_libvulkan_vkGetPhysicalDeviceQueueFamilyProperties2KHR(VkPhysicalDevice physical_device, uint32_t* count,
                                                                       guest_layout<VkQueueFamilyProperties2*> props) {
  GetPhysicalDeviceQueueFamilyProperties2(
    Host32(Host32_vkGetPhysicalDeviceQueueFamilyProperties2KHR, LDR_PTR(vkGetPhysicalDeviceQueueFamilyProperties2)), physical_device, count, props);
}

VkResult fexfn_impl_libvulkan_vkGetPhysicalDeviceSurfaceFormats2KHR(VkPhysicalDevice physical_device, const VkPhysicalDeviceSurfaceInfo2KHR* info,
                                                                    uint32_t* count, guest_layout<VkSurfaceFormat2KHR*> formats) {
  auto fn = Host32(Host32_vkGetPhysicalDeviceSurfaceFormats2KHR, LDR_PTR(vkGetPhysicalDeviceSurfaceFormats2KHR));
  return CallWithOutputArray(count, formats, [&](VkSurfaceFormat2KHR* host) { return fn(physical_device, info, count, host); });
}

static VkResult GetPhysicalDeviceToolProperties(PFN_vkGetPhysicalDeviceToolProperties fn, VkPhysicalDevice physical_device, uint32_t* count,
                                                guest_layout<VkPhysicalDeviceToolProperties*> props) {
  return CallWithOutputArray(count, props, [&](VkPhysicalDeviceToolProperties* host) { return fn(physical_device, count, host); });
}

VkResult fexfn_impl_libvulkan_vkGetPhysicalDeviceToolProperties(VkPhysicalDevice physical_device, uint32_t* count,
                                                                guest_layout<VkPhysicalDeviceToolProperties*> props) {
  return GetPhysicalDeviceToolProperties(Host32(Host32_vkGetPhysicalDeviceToolProperties, LDR_PTR(vkGetPhysicalDeviceToolProperties)),
                                         physical_device, count, props);
}

VkResult fexfn_impl_libvulkan_vkGetPhysicalDeviceToolPropertiesEXT(VkPhysicalDevice physical_device, uint32_t* count,
                                                                   guest_layout<VkPhysicalDeviceToolProperties*> props) {
  return GetPhysicalDeviceToolProperties(Host32(Host32_vkGetPhysicalDeviceToolPropertiesEXT, LDR_PTR(vkGetPhysicalDeviceToolProperties)),
                                         physical_device, count, props);
}

void fexfn_impl_libvulkan_vkGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, guest_layout<VkQueue*> queue) {
  VkQueue out;
  Host32(LDR_PTR(vkGetDeviceQueue2), device, "vkGetDeviceQueue2")(device, info, &out);
  *queue.get_pointer() = to_guest(to_host_layout(out));
}

// Mapped memory must be reachable from the 32-bit guest, so it's placed into a guest allocation with
// VK_EXT_map_memory_placed, always as a whole since partial placed maps are optional. Unmaps keep the range
// reserved until FEX releases it, so no host mapping can take it in between.
struct PlacedDevice32 {
  PFN_vkMapMemory2KHR map;
  PFN_vkUnmapMemory2KHR unmap;
};

struct DeviceMemory32 {
  VkDeviceSize size;
  VkDeviceSize requested_size;
  bool placeable;
  void* guest;
  size_t reserved;
};

static std::mutex Memory32Mutex;
static std::unordered_map<VkDevice, PlacedDevice32> PlacedDevices32;
// Non-dispatchable handles are only unique per device
static std::map<std::pair<VkDevice, VkDeviceMemory>, DeviceMemory32> DeviceMemories32;

// Whole placed maps need an allocation size aligned to minPlacedMemoryMapAlignment, which is at most this on
// devices that place maps
static constexpr VkDeviceSize PlacedAlignment32 = 4096;

static VkResult AllocateMemory32(PFN_vkAllocateMemory allocate, VkDevice device, const VkMemoryAllocateInfo* info,
                                 VkDeviceMemory* memory) {
  // Other chained structs can tie the size to an import, an export or a dedicated resource. Vulkan forbids placed
  // maps of imported host pointers.
  bool resizable = true;
  bool host_pointer = false;
  for (auto next = static_cast<const VkBaseInStructure*>(info->pNext); next; next = next->pNext) {
    resizable &= next->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO || next->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
    host_pointer |= next->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
  }
  auto host_info = *info;
  {
    std::lock_guard lk {Memory32Mutex};
    if (resizable && PlacedDevices32.contains(device)) {
      host_info.allocationSize = (info->allocationSize + PlacedAlignment32 - 1) & ~(PlacedAlignment32 - 1);
    }
  }
  auto ret = allocate(device, &host_info, nullptr, memory);
  if (ret == VK_SUCCESS) {
    const bool placeable = !host_pointer && host_info.allocationSize % PlacedAlignment32 == 0;
    std::lock_guard lk {Memory32Mutex};
    DeviceMemories32.insert_or_assign({device, *memory}, DeviceMemory32 {host_info.allocationSize, info->allocationSize, placeable, nullptr, 0});
  }
  return ret;
}

// A guest range may end at the end of the guest's allocation size, which isn't the end of a padded host allocation.
// Padded allocations are placed, so their mapping reaches the end of the host allocation.
static void ExtendPaddedRanges32(VkDevice device, std::span<VkMappedMemoryRange> ranges) {
  std::lock_guard lk {Memory32Mutex};
  for (auto& range : ranges) {
    auto mem = DeviceMemories32.find({device, range.memory});
    if (range.size != VK_WHOLE_SIZE && mem != DeviceMemories32.end() && mem->second.size != mem->second.requested_size &&
        range.offset + range.size == mem->second.requested_size) {
      range.size = VK_WHOLE_SIZE;
    }
  }
}

static VkResult MappedMemoryRanges(PFN_vkFlushMappedMemoryRanges fn, VkDevice device, uint32_t count, guest_layout<const VkMappedMemoryRange*> ranges) {
  auto host = RepackStructArray(count, ranges);
  ExtendPaddedRanges32(device, host);
  auto ret = fn(device, count, host.data());
  DeleteRepackedArray(host, ranges);
  return ret;
}

VkResult fexfn_impl_libvulkan_vkFlushMappedMemoryRanges(VkDevice device, uint32_t count, guest_layout<const VkMappedMemoryRange*> ranges) {
  return MappedMemoryRanges(Host32(LDR_PTR(vkFlushMappedMemoryRanges), device, "vkFlushMappedMemoryRanges"),
                            device, count, ranges);
}

VkResult fexfn_impl_libvulkan_vkInvalidateMappedMemoryRanges(VkDevice device, uint32_t count, guest_layout<const VkMappedMemoryRange*> ranges) {
  return MappedMemoryRanges(
    Host32(LDR_PTR(vkInvalidateMappedMemoryRanges), device, "vkInvalidateMappedMemoryRanges"), device,
    count, ranges);
}

static VkResult HostDeviceExtensions32(VkPhysicalDevice physical_device, const char* layer, std::vector<VkExtensionProperties>& exts) {
  auto fn = Host32(Host32_vkEnumerateDeviceExtensionProperties, LDR_PTR(vkEnumerateDeviceExtensionProperties));
  for (int attempt = 0; attempt < 8; ++attempt) {
    uint32_t count = 0;
    if (auto ret = fn(physical_device, layer, &count, nullptr); ret != VK_SUCCESS || !count) {
      exts.clear();
      return ret;
    }
    exts.resize(count);
    auto ret = fn(physical_device, layer, &count, exts.data());
    exts.resize(count);
    if (ret != VK_INCOMPLETE) {
      return ret;
    }
  }
  return VK_INCOMPLETE;
}

static bool HasDeviceExtension32(VkPhysicalDevice physical_device, const char* name) {
  std::vector<VkExtensionProperties> exts;
  if (HostDeviceExtensions32(physical_device, nullptr, exts) != VK_SUCCESS) {
    return false;
  }
  return std::any_of(exts.begin(), exts.end(), [name](const VkExtensionProperties& ext) { return !strcmp(ext.extensionName, name); });
}

static VkResult CreateDevice32(VkPhysicalDevice physical_device, const VkDeviceCreateInfo* info, VkDevice* out) {
  VkPhysicalDeviceMapMemoryPlacedFeaturesEXT placed_features {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
  VkPhysicalDeviceMapMemoryPlacedPropertiesEXT placed_props {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT};
  const bool has_placed = FEX::HLE::MapGuestMemory && HasDeviceExtension32(physical_device, VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME) &&
                          HasDeviceExtension32(physical_device, VK_KHR_MAP_MEMORY_2_EXTENSION_NAME);
  if (has_placed) {
    VkPhysicalDeviceFeatures2 features {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &placed_features};
    LDR_PTR(vkGetPhysicalDeviceFeatures2)(physical_device, &features);
    VkPhysicalDeviceProperties2 props {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &placed_props};
    LDR_PTR(vkGetPhysicalDeviceProperties2)(physical_device, &props);
  }
  if (!has_placed || !placed_features.memoryMapPlaced || !placed_features.memoryUnmapReserve ||
      placed_props.minPlacedMemoryMapAlignment > PlacedAlignment32) {
    fprintf(stderr, "WARNING: The Vulkan driver can't place mapped memory, so 32-bit guests can't map device memory\n");
    auto ret = LDR_PTR(vkCreateDevice)(physical_device, info, nullptr, out);
    if (ret == VK_SUCCESS) {
      std::lock_guard lk {Memory32Mutex};
      PlacedDevices32.erase(*out);
    }
    return ret;
  }

  std::vector<const char*> exts(info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);
  for (auto name : {VK_KHR_MAP_MEMORY_2_EXTENSION_NAME, VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME}) {
    if (std::none_of(exts.begin(), exts.end(), [name](const char* ext) { return !strcmp(ext, name); })) {
      exts.push_back(name);
    }
  }
  VkPhysicalDeviceMapMemoryPlacedFeaturesEXT enable_placed {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT,
                                                            const_cast<void*>(info->pNext), VK_TRUE, VK_FALSE, VK_TRUE};
  auto host_info = *info;
  host_info.pNext = &enable_placed;
  host_info.enabledExtensionCount = exts.size();
  host_info.ppEnabledExtensionNames = exts.data();
  auto ret = LDR_PTR(vkCreateDevice)(physical_device, &host_info, nullptr, out);
  if (ret != VK_SUCCESS) {
    return ret;
  }

  PlacedDevice32 device {
    reinterpret_cast<PFN_vkMapMemory2KHR>(LDR_PTR(vkGetDeviceProcAddr)(*out, "vkMapMemory2KHR")),
    reinterpret_cast<PFN_vkUnmapMemory2KHR>(LDR_PTR(vkGetDeviceProcAddr)(*out, "vkUnmapMemory2KHR")),
  };
  std::lock_guard lk {Memory32Mutex};
  if (device.map && device.unmap) {
    PlacedDevices32.insert_or_assign(*out, device);
  } else {
    PlacedDevices32.erase(*out);
  }
  return ret;
}

static VkResult UnmapReserved32(PFN_vkUnmapMemory2KHR unmap, VkDevice device, VkDeviceMemory memory) {
  VkMemoryUnmapInfo info {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO, nullptr, VK_MEMORY_UNMAP_RESERVE_BIT_EXT, memory};
  return unmap(device, &info);
}

static void FreeMemory32(PFN_vkFreeMemory free_memory, VkDevice device, VkDeviceMemory memory) {
  std::lock_guard lk {Memory32Mutex};
  auto placed = PlacedDevices32.find(device);
  auto mem = DeviceMemories32.find({device, memory});
  const bool kept_reserved = mem != DeviceMemories32.end() && mem->second.guest && placed != PlacedDevices32.end() &&
                             UnmapReserved32(placed->second.unmap, device, memory) == VK_SUCCESS;
  free_memory(device, memory, nullptr);
  if (mem != DeviceMemories32.end()) {
    if (kept_reserved) {
      FEX::HLE::UnmapGuestMemory(mem->second.guest, mem->second.reserved);
    }
    DeviceMemories32.erase(mem);
  }
}

static VkResult MapMemory32(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, guest_layout<void**> data) {
  std::unique_lock lk {Memory32Mutex};
  auto placed = PlacedDevices32.find(device);
  auto mem = DeviceMemories32.find({device, memory});
  void* mapped = nullptr;
  if (placed == PlacedDevices32.end() || mem == DeviceMemories32.end() || !mem->second.placeable) {
    VkDeviceSize length = size;
    if (size == VK_WHOLE_SIZE) {
      length = mem != DeviceMemories32.end() && mem->second.size > offset ? mem->second.size - offset : 0;
    }
    lk.unlock();
    auto map = LDR_PTR(vkMapMemory) ? LDR_PTR(vkMapMemory) : reinterpret_cast<PFN_vkMapMemory>(LDR_PTR(vkGetDeviceProcAddr)(device, "vkMapMemory"));
    auto ret = map(device, memory, offset, size, 0, &mapped);
    if (ret != VK_SUCCESS) {
      return ret;
    }
    if (!length || reinterpret_cast<uintptr_t>(mapped) + length > (uint64_t {1} << 32)) {
      Host32(LDR_PTR(vkUnmapMemory), device, "vkUnmapMemory")(device, memory);
      return VK_ERROR_MEMORY_MAP_FAILED;
    }
  } else if (mem->second.guest) {
    mapped = static_cast<char*>(mem->second.guest) + offset;
  } else {
    // The driver maps its whole buffer object, which can be larger than the allocation
    const size_t reserved = (mem->second.size + 0xffff) & ~size_t {0xffff};
    void* guest = FEX::HLE::MapGuestMemory(reserved);
    if (!guest) {
      return VK_ERROR_MEMORY_MAP_FAILED;
    }
    VkMemoryMapPlacedInfoEXT placed_info {VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, nullptr, guest};
    VkMemoryMapInfo info {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO, &placed_info, VK_MEMORY_MAP_PLACED_BIT_EXT, memory, 0, VK_WHOLE_SIZE};
    auto ret = placed->second.map(device, &info, &mapped);
    if (ret == VK_SUCCESS && mapped != guest) {
      VkMemoryUnmapInfo unmap_info {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO, nullptr, 0, memory};
      placed->second.unmap(device, &unmap_info);
      ret = VK_ERROR_MEMORY_MAP_FAILED;
    }
    if (ret != VK_SUCCESS) {
      FEX::HLE::UnmapGuestMemory(guest, reserved);
      return ret;
    }
    mem->second.guest = guest;
    mem->second.reserved = reserved;
    mapped = static_cast<char*>(guest) + offset;
  }
  host_layout<void*> host_data {};
  host_data.data = mapped;
  *data.get_pointer() = to_guest(host_data);
  return VK_SUCCESS;
}

// Empty when the memory isn't placed. A failed unmap leaves the memory mapped at its guest address, where the
// next map finds it.
static std::optional<VkResult> UnmapPlaced32(VkDevice device, VkDeviceMemory memory) {
  std::lock_guard lk {Memory32Mutex};
  auto placed = PlacedDevices32.find(device);
  auto mem = DeviceMemories32.find({device, memory});
  if (placed == PlacedDevices32.end() || mem == DeviceMemories32.end() || !mem->second.guest) {
    return std::nullopt;
  }
  if (auto ret = UnmapReserved32(placed->second.unmap, device, memory); ret != VK_SUCCESS) {
    return ret;
  }
  FEX::HLE::UnmapGuestMemory(mem->second.guest, mem->second.reserved);
  mem->second.guest = nullptr;
  return VK_SUCCESS;
}

VkResult fexfn_impl_libvulkan_vkMapMemory2(VkDevice device, const VkMemoryMapInfo* info, guest_layout<void**> data) {
  return MapMemory32(device, info->memory, info->offset, info->size, data);
}

VkResult fexfn_impl_libvulkan_vkMapMemory2KHR(VkDevice device, const VkMemoryMapInfo* info, guest_layout<void**> data) {
  return MapMemory32(device, info->memory, info->offset, info->size, data);
}

void fexfn_impl_libvulkan_vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
  if (!UnmapPlaced32(device, memory)) {
    Host32(LDR_PTR(vkUnmapMemory), device, "vkUnmapMemory")(device, memory);
  }
}

VkResult fexfn_impl_libvulkan_vkUnmapMemory2(VkDevice device, const VkMemoryUnmapInfo* info) {
  if (auto ret = UnmapPlaced32(device, info->memory)) {
    return *ret;
  }
  return Host32(LDR_PTR(vkUnmapMemory2), device, "vkUnmapMemory2")(device, info);
}

VkResult fexfn_impl_libvulkan_vkUnmapMemory2KHR(VkDevice device, const VkMemoryUnmapInfo* info) {
  if (auto ret = UnmapPlaced32(device, info->memory)) {
    return *ret;
  }
  return Host32(LDR_PTR(vkUnmapMemory2KHR), device, "vkUnmapMemory2KHR")(device, info);
}

// Command buffers are the only dispatchable objects guests create and destroy in bulk, so their handle
// slots are reused. Destroying a pool frees its command buffers.
static std::mutex CommandPools32Mutex;
static std::map<std::pair<VkDevice, VkCommandPool>, std::unordered_set<VkCommandBuffer>> CommandPools32;

static void TrackCommandBuffers32(VkDevice device, VkCommandPool pool, std::span<const VkCommandBuffer> buffers) {
  std::lock_guard lk {CommandPools32Mutex};
  CommandPools32[{device, pool}].insert(buffers.begin(), buffers.end());
}

static void ForgetCommandBuffers32(VkDevice device, VkCommandPool pool, std::span<const VkCommandBuffer> buffers) {
  std::lock_guard lk {CommandPools32Mutex};
  auto it = CommandPools32.find({device, pool});
  for (auto buffer : buffers) {
    if (buffer && it != CommandPools32.end() && it->second.erase(buffer)) {
      ForgetHostObject(buffer);
    }
  }
}

void fexfn_impl_libvulkan_vkDestroyCommandPool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks*) {
  {
    std::lock_guard lk {CommandPools32Mutex};
    if (auto it = CommandPools32.find({device, pool}); it != CommandPools32.end()) {
      for (auto buffer : it->second) {
        ForgetHostObject(buffer);
      }
      CommandPools32.erase(it);
    }
  }
  Host32(LDR_PTR(vkDestroyCommandPool), device, "vkDestroyCommandPool")(device, pool, nullptr);
}

static VkResult QueueSubmit2(PFN_vkQueueSubmit2 fn, VkQueue queue, uint32_t count, guest_layout<const VkSubmitInfo2*> submits, VkFence fence) {
  auto host = RepackStructArray(count, submits);
  auto ret = fn(queue, count, host.data(), fence);
  DeleteRepackedArray(host, submits);
  return ret;
}

VkResult fexfn_impl_libvulkan_vkQueueSubmit2(VkQueue queue, uint32_t count, guest_layout<const VkSubmitInfo2*> submits, VkFence fence) {
  return QueueSubmit2(Host32(Host32_vkQueueSubmit2, LDR_PTR(vkQueueSubmit2)), queue, count, submits, fence);
}

VkResult fexfn_impl_libvulkan_vkQueueSubmit2KHR(VkQueue queue, uint32_t count, guest_layout<const VkSubmitInfo2*> submits, VkFence fence) {
  return QueueSubmit2(Host32(Host32_vkQueueSubmit2KHR, LDR_PTR(vkQueueSubmit2KHR)), queue, count, submits, fence);
}

// Device extensions whose commands or chained structs this thunk can't forward for 32-bit guests
static const std::unordered_set<std::string_view> UnsupportedDeviceExtensions32 = {
  "VK_AMDX_dense_geometry_format",
  "VK_AMDX_shader_enqueue",
  "VK_AMD_anti_lag",
  "VK_AMD_display_native_hdr",
  "VK_AMD_draw_indirect_count",
  "VK_AMD_gpa_interface",
  "VK_AMD_shader_info",
  "VK_ANDROID_external_format_resolve",
  "VK_ANDROID_external_memory_android_hardware_buffer",
  "VK_ARM_data_graph",
  "VK_ARM_data_graph_instruction_set_tosa",
  "VK_ARM_data_graph_optical_flow",
  "VK_ARM_performance_counters_by_region",
  "VK_ARM_render_pass_striped",
  "VK_ARM_scheduling_controls",
  "VK_ARM_shader_instrumentation",
  "VK_ARM_tensors",
  "VK_EXT_buffer_device_address",
  "VK_EXT_cooperative_matrix_maintenance1",
  "VK_EXT_custom_resolve",
  "VK_EXT_debug_marker",
  "VK_EXT_descriptor_buffer",
  "VK_EXT_descriptor_heap",
  "VK_EXT_device_fault",
  "VK_EXT_device_generated_commands",
  "VK_EXT_device_memory_report",
  "VK_EXT_discard_rectangles",
  "VK_EXT_display_control",
  "VK_EXT_external_memory_metal",
  "VK_EXT_fragment_density_map_offset",
  "VK_EXT_full_screen_exclusive",
  "VK_EXT_hdr_metadata",
  "VK_EXT_host_image_copy",
  "VK_EXT_host_query_reset",
  "VK_EXT_image_drm_format_modifier",
  "VK_EXT_map_memory_placed",
  "VK_EXT_memory_decompression",
  "VK_EXT_metal_objects",
  "VK_EXT_mutable_descriptor_type",
  "VK_EXT_opacity_micromap",
  "VK_EXT_pipeline_properties",
  "VK_EXT_present_timing",
  "VK_EXT_primitive_restart_index",
  "VK_EXT_private_data",
  "VK_EXT_sample_locations",
  "VK_EXT_shader_object",
  "VK_EXT_validation_cache",
  "VK_FUCHSIA_buffer_collection",
  "VK_FUCHSIA_external_memory",
  "VK_FUCHSIA_external_semaphore",
  "VK_GGP_frame_token",
  "VK_GOOGLE_display_timing",
  "VK_HUAWEI_cluster_culling_shader",
  "VK_HUAWEI_invocation_mask",
  "VK_HUAWEI_subpass_shading",
  "VK_INTEL_performance_query",
  "VK_KHR_acceleration_structure",
  "VK_KHR_cooperative_matrix",
  "VK_KHR_copy_memory_indirect",
  "VK_KHR_deferred_host_operations",
  "VK_KHR_device_address_commands",
  "VK_KHR_device_fault",
  "VK_KHR_device_group",
  "VK_KHR_display_swapchain",
  "VK_KHR_dynamic_rendering_local_read",
  "VK_KHR_external_fence_win32",
  "VK_KHR_external_memory_win32",
  "VK_KHR_external_semaphore_win32",
  "VK_KHR_fragment_shading_rate",
  "VK_KHR_get_memory_requirements2",
  "VK_KHR_incremental_present",
  "VK_KHR_maintenance10",
  "VK_KHR_maintenance4",
  "VK_KHR_maintenance7",
  "VK_KHR_opacity_micromap",
  "VK_KHR_performance_query",
  "VK_KHR_pipeline_binary",
  "VK_KHR_pipeline_executable_properties",
  "VK_KHR_portability_subset",
  "VK_KHR_ray_tracing_maintenance1",
  "VK_KHR_ray_tracing_pipeline",
  "VK_KHR_sampler_ycbcr_conversion",
  "VK_KHR_shared_presentable_image",
  "VK_KHR_video_decode_av1",
  "VK_KHR_video_decode_h264",
  "VK_KHR_video_decode_h265",
  "VK_KHR_video_decode_queue",
  "VK_KHR_video_decode_vp9",
  "VK_KHR_video_encode_av1",
  "VK_KHR_video_encode_h264",
  "VK_KHR_video_encode_h265",
  "VK_KHR_video_encode_queue",
  "VK_KHR_video_maintenance2",
  "VK_KHR_video_queue",
  "VK_KHR_win32_keyed_mutex",
  "VK_NVX_binary_import",
  "VK_NVX_image_view_handle",
  "VK_NV_acquire_winrt_display",
  "VK_NV_clip_space_w_scaling",
  "VK_NV_cluster_acceleration_structure",
  "VK_NV_compute_occupancy_priority",
  "VK_NV_cooperative_matrix",
  "VK_NV_cooperative_matrix2",
  "VK_NV_cooperative_vector",
  "VK_NV_copy_memory_indirect",
  "VK_NV_coverage_reduction_mode",
  "VK_NV_cuda_kernel_launch",
  "VK_NV_device_diagnostic_checkpoints",
  "VK_NV_device_generated_commands",
  "VK_NV_device_generated_commands_compute",
  "VK_NV_displacement_micromap",
  "VK_NV_external_compute_queue",
  "VK_NV_external_memory_rdma",
  "VK_NV_external_memory_win32",
  "VK_NV_fragment_shading_rate_enums",
  "VK_NV_low_latency",
  "VK_NV_low_latency2",
  "VK_NV_memory_decompression",
  "VK_NV_mesh_shader",
  "VK_NV_optical_flow",
  "VK_NV_partitioned_acceleration_structure",
  "VK_NV_ray_tracing",
  "VK_NV_ray_tracing_linear_swept_spheres",
  "VK_NV_ray_tracing_motion_blur",
  "VK_NV_scissor_exclusive",
  "VK_NV_shading_rate_image",
  "VK_NV_win32_keyed_mutex",
  "VK_OHOS_external_memory",
  "VK_QCOM_queue_perf_hint",
  "VK_QCOM_tile_memory_heap",
  "VK_QCOM_tile_properties",
  "VK_QCOM_tile_shading",
  "VK_QNX_external_memory_screen_buffer",
  "VK_VALVE_descriptor_set_host_mapping",
};

VkResult fexfn_impl_libvulkan_vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physical_device, const char* layer, uint32_t* count,
                                                                   VkExtensionProperties* props) {
  std::vector<VkExtensionProperties> all;
  if (auto ret = HostDeviceExtensions32(physical_device, layer, all); ret != VK_SUCCESS) {
    return ret;
  }
  std::erase_if(all, [](const VkExtensionProperties& ext) { return UnsupportedDeviceExtensions32.contains(ext.extensionName); });
  if (!props) {
    *count = all.size();
    return VK_SUCCESS;
  }
  const uint32_t written = std::min<uint32_t>(*count, all.size());
  std::copy_n(all.begin(), written, props);
  *count = written;
  return written < all.size() ? VK_INCOMPLETE : VK_SUCCESS;
}

// The guest's VkPhysicalDeviceGroupProperties, with 32-bit handles. No struct extends it.
struct PhysicalDeviceGroupProperties32 {
  VkStructureType sType;
  uint32_t pNext;
  uint32_t physicalDeviceCount;
  uint32_t physicalDevices[VK_MAX_DEVICE_GROUP_SIZE];
  VkBool32 subsetAllocation;
};
static_assert(sizeof(PhysicalDeviceGroupProperties32) == 144);

static VkResult EnumeratePhysicalDeviceGroups(PFN_vkEnumeratePhysicalDeviceGroups fn, VkInstance instance, uint32_t* count,
                                              guest_layout<VkPhysicalDeviceGroupProperties*> props) {
  auto guest = reinterpret_cast<PhysicalDeviceGroupProperties32*>(uintptr_t {props.data});
  if (!guest) {
    return fn(instance, count, nullptr);
  }
  const uint32_t capacity = *count;
  std::vector<VkPhysicalDeviceGroupProperties> host(std::max(capacity, 1u), {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES});
  auto ret = fn(instance, count, host.data());
  if (ret != VK_SUCCESS && ret != VK_INCOMPLETE) {
    return ret;
  }
  for (uint32_t i = 0; i < std::min(capacity, *count); ++i) {
    guest[i].physicalDeviceCount = host[i].physicalDeviceCount;
    for (uint32_t j = 0; j < VK_MAX_DEVICE_GROUP_SIZE; ++j) {
      guest[i].physicalDevices[j] = j < host[i].physicalDeviceCount ? HostObjectToGuest(host[i].physicalDevices[j]) : 0;
    }
    guest[i].subsetAllocation = host[i].subsetAllocation;
  }
  return ret;
}

VkResult fexfn_impl_libvulkan_vkEnumeratePhysicalDeviceGroups(VkInstance instance, uint32_t* count,
                                                              guest_layout<VkPhysicalDeviceGroupProperties*> props) {
  return EnumeratePhysicalDeviceGroups(Host32(Host32_vkEnumeratePhysicalDeviceGroups, LDR_PTR(vkEnumeratePhysicalDeviceGroups)), instance,
                                       count, props);
}

VkResult fexfn_impl_libvulkan_vkEnumeratePhysicalDeviceGroupsKHR(VkInstance instance, uint32_t* count,
                                                                 guest_layout<VkPhysicalDeviceGroupProperties*> props) {
  return EnumeratePhysicalDeviceGroups(Host32(Host32_vkEnumeratePhysicalDeviceGroupsKHR, LDR_PTR(vkEnumeratePhysicalDeviceGroups)), instance,
                                       count, props);
}

VkResult fexfn_impl_libvulkan_vkSetPrivateData(VkDevice device, VkObjectType type, uint64_t handle, VkPrivateDataSlot slot, uint64_t data) {
  auto fn = Host32(LDR_PTR(vkSetPrivateData), device, "vkSetPrivateData");
  return fn(device, type, HostObjectHandle32(type, handle), slot, data);
}

void fexfn_impl_libvulkan_vkGetPrivateData(VkDevice device, VkObjectType type, uint64_t handle, VkPrivateDataSlot slot, uint64_t* data) {
  auto fn = Host32(LDR_PTR(vkGetPrivateData), device, "vkGetPrivateData");
  fn(device, type, HostObjectHandle32(type, handle), slot, data);
}

struct Custom32Function {
  std::string_view name;
  PFN_vkVoidFunction impl;
  void (*remember)(PFN_vkVoidFunction host);
};

#define CUSTOM32(name)                                                                                     \
  Custom32Function {                                                                                       \
    #name, (PFN_vkVoidFunction)fexfn_impl_libvulkan_##name, [](PFN_vkVoidFunction host) {                  \
      std::atomic_ref(Host32_##name).store(reinterpret_cast<PFN_##name>(host), std::memory_order_relaxed); \
    }                                                                                                      \
  }
#define CUSTOM32_DEVICE(name) Custom32Function {#name, (PFN_vkVoidFunction)fexfn_impl_libvulkan_##name, nullptr}
static const Custom32Function Custom32Functions[] = {
  CUSTOM32_DEVICE(vkBindBufferMemory2),
  CUSTOM32_DEVICE(vkBindBufferMemory2KHR),
  CUSTOM32_DEVICE(vkBindImageMemory2),
  CUSTOM32_DEVICE(vkBindImageMemory2KHR),
  CUSTOM32(vkCmdExecuteCommands),
  CUSTOM32(vkCmdPushDescriptorSet),
  CUSTOM32(vkCmdPushDescriptorSetKHR),
  CUSTOM32(vkCmdPipelineBarrier),
  CUSTOM32(vkCmdWaitEvents),
  CUSTOM32(vkCmdWaitEvents2),
  CUSTOM32(vkCmdWaitEvents2KHR),
  CUSTOM32_DEVICE(vkCreateComputePipelines),
  CUSTOM32_DEVICE(vkCreateGraphicsPipelines),
  CUSTOM32_DEVICE(vkFlushMappedMemoryRanges),
  CUSTOM32_DEVICE(vkInvalidateMappedMemoryRanges),
  CUSTOM32_DEVICE(vkGetCalibratedTimestampsKHR),
  CUSTOM32_DEVICE(vkGetCalibratedTimestampsEXT),
  CUSTOM32(vkGetPhysicalDeviceQueueFamilyProperties2),
  CUSTOM32(vkGetPhysicalDeviceQueueFamilyProperties2KHR),
  CUSTOM32(vkGetPhysicalDeviceSurfaceFormats2KHR),
  CUSTOM32(vkGetPhysicalDeviceToolProperties),
  CUSTOM32(vkGetPhysicalDeviceToolPropertiesEXT),
  CUSTOM32_DEVICE(vkGetDeviceQueue2),
  CUSTOM32_DEVICE(vkMapMemory2),
  CUSTOM32_DEVICE(vkMapMemory2KHR),
  CUSTOM32_DEVICE(vkUnmapMemory),
  CUSTOM32_DEVICE(vkUnmapMemory2),
  CUSTOM32_DEVICE(vkUnmapMemory2KHR),
  CUSTOM32(vkQueueSubmit2),
  CUSTOM32(vkQueueSubmit2KHR),
  CUSTOM32(vkEnumerateDeviceExtensionProperties),
  CUSTOM32_DEVICE(vkDestroyCommandPool),
  CUSTOM32(vkEnumeratePhysicalDeviceGroups),
  CUSTOM32(vkEnumeratePhysicalDeviceGroupsKHR),
  CUSTOM32_DEVICE(vkSetPrivateData),
  CUSTOM32_DEVICE(vkGetPrivateData),
};
#undef CUSTOM32
#undef CUSTOM32_DEVICE

static PFN_vkVoidFunction LookupCustom32Function(std::string_view name, VkInstance instance, VkDevice device) {
  for (auto& fn : Custom32Functions) {
    if (fn.name != name) {
      continue;
    }
    auto host = device ? LDR_PTR(vkGetDeviceProcAddr)(device, fn.name.data()) : LDR_PTR(vkGetInstanceProcAddr)(instance, fn.name.data());
    if (!host) {
      return nullptr;
    }
    if (fn.remember) {
      fn.remember(host);
    }
    return fn.impl;
  }
  return nullptr;
}

// Generated commands read these slots without synchronization. Each is written at most once, while still empty,
// under a lock that every lookup and device creation takes before the guest can call the command.
static std::mutex RememberMutex;

template<typename Fn>
static void RememberOnce(Fn*& slot, PFN_vkVoidFunction fn) {
  std::lock_guard lk {RememberMutex};
  if (!slot) {
    slot = reinterpret_cast<Fn*>(fn);
  }
}

static PFN_vkVoidFunction RememberHost32Function(std::string_view name, PFN_vkVoidFunction fn) {
  static const std::unordered_map<std::string_view, void (*)(PFN_vkVoidFunction)> slots {
    {"vkAcquireNextImage2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkAcquireNextImage2KHR, fn); }},
    {"vkAcquireNextImageKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkAcquireNextImageKHR, fn); }},
    {"vkAllocateDescriptorSets", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkAllocateDescriptorSets, fn); }},
    {"vkBeginCommandBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkBeginCommandBuffer, fn); }},
    {"vkBindBufferMemory", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkBindBufferMemory, fn); }},
    {"vkBindBufferMemory2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkBindBufferMemory2, fn); }},
    {"vkBindBufferMemory2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkBindBufferMemory2KHR, fn); }},
    {"vkBindImageMemory", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkBindImageMemory, fn); }},
    {"vkBindImageMemory2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkBindImageMemory2, fn); }},
    {"vkBindImageMemory2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkBindImageMemory2KHR, fn); }},
    {"vkCmdBeginConditionalRenderingEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginConditionalRenderingEXT, fn); }},
    {"vkCmdBeginDebugUtilsLabelEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginDebugUtilsLabelEXT, fn); }},
    {"vkCmdBeginQuery", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginQuery, fn); }},
    {"vkCmdBeginQueryIndexedEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginQueryIndexedEXT, fn); }},
    {"vkCmdBeginRenderPass", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginRenderPass, fn); }},
    {"vkCmdBeginRenderPass2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginRenderPass2, fn); }},
    {"vkCmdBeginRenderPass2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginRenderPass2KHR, fn); }},
    {"vkCmdBeginRendering", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginRendering, fn); }},
    {"vkCmdBeginRenderingKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginRenderingKHR, fn); }},
    {"vkCmdBeginTransformFeedbackEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBeginTransformFeedbackEXT, fn); }},
    {"vkCmdBindDescriptorBufferEmbeddedSamplers2EXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindDescriptorBufferEmbeddedSamplers2EXT, fn); }},
    {"vkCmdBindDescriptorBufferEmbeddedSamplersEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindDescriptorBufferEmbeddedSamplersEXT, fn); }},
    {"vkCmdBindDescriptorBuffersEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindDescriptorBuffersEXT, fn); }},
    {"vkCmdBindDescriptorSets", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindDescriptorSets, fn); }},
    {"vkCmdBindDescriptorSets2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindDescriptorSets2, fn); }},
    {"vkCmdBindDescriptorSets2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindDescriptorSets2KHR, fn); }},
    {"vkCmdBindIndexBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindIndexBuffer, fn); }},
    {"vkCmdBindIndexBuffer2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindIndexBuffer2, fn); }},
    {"vkCmdBindIndexBuffer2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindIndexBuffer2KHR, fn); }},
    {"vkCmdBindPipeline", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindPipeline, fn); }},
    {"vkCmdBindResourceHeapEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindResourceHeapEXT, fn); }},
    {"vkCmdBindSamplerHeapEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindSamplerHeapEXT, fn); }},
    {"vkCmdBindShadersEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindShadersEXT, fn); }},
    {"vkCmdBindTransformFeedbackBuffersEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindTransformFeedbackBuffersEXT, fn); }},
    {"vkCmdBindVertexBuffers", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindVertexBuffers, fn); }},
    {"vkCmdBindVertexBuffers2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindVertexBuffers2, fn); }},
    {"vkCmdBindVertexBuffers2EXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBindVertexBuffers2EXT, fn); }},
    {"vkCmdBlitImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBlitImage, fn); }},
    {"vkCmdBlitImage2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBlitImage2, fn); }},
    {"vkCmdBlitImage2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdBlitImage2KHR, fn); }},
    {"vkCmdClearAttachments", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdClearAttachments, fn); }},
    {"vkCmdClearColorImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdClearColorImage, fn); }},
    {"vkCmdClearDepthStencilImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdClearDepthStencilImage, fn); }},
    {"vkCmdCopyBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyBuffer, fn); }},
    {"vkCmdCopyBuffer2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyBuffer2, fn); }},
    {"vkCmdCopyBuffer2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyBuffer2KHR, fn); }},
    {"vkCmdCopyBufferToImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyBufferToImage, fn); }},
    {"vkCmdCopyBufferToImage2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyBufferToImage2, fn); }},
    {"vkCmdCopyBufferToImage2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyBufferToImage2KHR, fn); }},
    {"vkCmdCopyImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyImage, fn); }},
    {"vkCmdCopyImage2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyImage2, fn); }},
    {"vkCmdCopyImage2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyImage2KHR, fn); }},
    {"vkCmdCopyImageToBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyImageToBuffer, fn); }},
    {"vkCmdCopyImageToBuffer2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyImageToBuffer2, fn); }},
    {"vkCmdCopyImageToBuffer2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyImageToBuffer2KHR, fn); }},
    {"vkCmdCopyQueryPoolResults", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdCopyQueryPoolResults, fn); }},
    {"vkCmdDecompressMemoryIndirectCountEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDecompressMemoryIndirectCountEXT, fn); }},
    {"vkCmdDispatch", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDispatch, fn); }},
    {"vkCmdDispatchBase", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDispatchBase, fn); }},
    {"vkCmdDispatchIndirect", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDispatchIndirect, fn); }},
    {"vkCmdDraw", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDraw, fn); }},
    {"vkCmdDrawIndexed", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndexed, fn); }},
    {"vkCmdDrawIndexedIndirect", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndexedIndirect, fn); }},
    {"vkCmdDrawIndexedIndirectCount", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndexedIndirectCount, fn); }},
    {"vkCmdDrawIndexedIndirectCountKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndexedIndirectCountKHR, fn); }},
    {"vkCmdDrawIndirect", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndirect, fn); }},
    {"vkCmdDrawIndirectByteCountEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndirectByteCountEXT, fn); }},
    {"vkCmdDrawIndirectCount", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndirectCount, fn); }},
    {"vkCmdDrawIndirectCountKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawIndirectCountKHR, fn); }},
    {"vkCmdDrawMeshTasksEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawMeshTasksEXT, fn); }},
    {"vkCmdDrawMeshTasksIndirectCountEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawMeshTasksIndirectCountEXT, fn); }},
    {"vkCmdDrawMeshTasksIndirectEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawMeshTasksIndirectEXT, fn); }},
    {"vkCmdDrawMultiEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawMultiEXT, fn); }},
    {"vkCmdDrawMultiIndexedEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdDrawMultiIndexedEXT, fn); }},
    {"vkCmdEndConditionalRenderingEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndConditionalRenderingEXT, fn); }},
    {"vkCmdEndDebugUtilsLabelEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndDebugUtilsLabelEXT, fn); }},
    {"vkCmdEndQuery", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndQuery, fn); }},
    {"vkCmdEndQueryIndexedEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndQueryIndexedEXT, fn); }},
    {"vkCmdEndRenderPass", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndRenderPass, fn); }},
    {"vkCmdEndRenderPass2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndRenderPass2, fn); }},
    {"vkCmdEndRenderPass2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndRenderPass2KHR, fn); }},
    {"vkCmdEndRendering", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndRendering, fn); }},
    {"vkCmdEndRenderingKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndRenderingKHR, fn); }},
    {"vkCmdEndTransformFeedbackEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdEndTransformFeedbackEXT, fn); }},
    {"vkCmdExecuteCommands", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdExecuteCommands, fn); }},
    {"vkCmdFillBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdFillBuffer, fn); }},
    {"vkCmdInsertDebugUtilsLabelEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdInsertDebugUtilsLabelEXT, fn); }},
    {"vkCmdNextSubpass", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdNextSubpass, fn); }},
    {"vkCmdNextSubpass2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdNextSubpass2, fn); }},
    {"vkCmdNextSubpass2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdNextSubpass2KHR, fn); }},
    {"vkCmdPipelineBarrier", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPipelineBarrier, fn); }},
    {"vkCmdPipelineBarrier2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPipelineBarrier2, fn); }},
    {"vkCmdPipelineBarrier2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPipelineBarrier2KHR, fn); }},
    {"vkCmdPushConstants", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushConstants, fn); }},
    {"vkCmdPushConstants2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushConstants2, fn); }},
    {"vkCmdPushConstants2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushConstants2KHR, fn); }},
    {"vkCmdPushDescriptorSet", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSet, fn); }},
    {"vkCmdPushDescriptorSet2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSet2, fn); }},
    {"vkCmdPushDescriptorSet2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSet2KHR, fn); }},
    {"vkCmdPushDescriptorSetKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSetKHR, fn); }},
    {"vkCmdPushDescriptorSetWithTemplate", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSetWithTemplate, fn); }},
    {"vkCmdPushDescriptorSetWithTemplate2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSetWithTemplate2, fn); }},
    {"vkCmdPushDescriptorSetWithTemplate2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSetWithTemplate2KHR, fn); }},
    {"vkCmdPushDescriptorSetWithTemplateKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdPushDescriptorSetWithTemplateKHR, fn); }},
    {"vkCmdResetEvent", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdResetEvent, fn); }},
    {"vkCmdResetEvent2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdResetEvent2, fn); }},
    {"vkCmdResetEvent2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdResetEvent2KHR, fn); }},
    {"vkCmdResetQueryPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdResetQueryPool, fn); }},
    {"vkCmdResolveImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdResolveImage, fn); }},
    {"vkCmdResolveImage2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdResolveImage2, fn); }},
    {"vkCmdResolveImage2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdResolveImage2KHR, fn); }},
    {"vkCmdSetAlphaToCoverageEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetAlphaToCoverageEnableEXT, fn); }},
    {"vkCmdSetAlphaToOneEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetAlphaToOneEnableEXT, fn); }},
    {"vkCmdSetAttachmentFeedbackLoopEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetAttachmentFeedbackLoopEnableEXT, fn); }},
    {"vkCmdSetBlendConstants", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetBlendConstants, fn); }},
    {"vkCmdSetCheckpointNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCheckpointNV, fn); }},
    {"vkCmdSetColorBlendAdvancedEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetColorBlendAdvancedEXT, fn); }},
    {"vkCmdSetColorBlendEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetColorBlendEnableEXT, fn); }},
    {"vkCmdSetColorBlendEquationEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetColorBlendEquationEXT, fn); }},
    {"vkCmdSetColorWriteEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetColorWriteEnableEXT, fn); }},
    {"vkCmdSetColorWriteMaskEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetColorWriteMaskEXT, fn); }},
    {"vkCmdSetConservativeRasterizationModeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetConservativeRasterizationModeEXT, fn); }},
    {"vkCmdSetCoverageModulationModeNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCoverageModulationModeNV, fn); }},
    {"vkCmdSetCoverageModulationTableEnableNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCoverageModulationTableEnableNV, fn); }},
    {"vkCmdSetCoverageModulationTableNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCoverageModulationTableNV, fn); }},
    {"vkCmdSetCoverageReductionModeNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCoverageReductionModeNV, fn); }},
    {"vkCmdSetCoverageToColorEnableNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCoverageToColorEnableNV, fn); }},
    {"vkCmdSetCoverageToColorLocationNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCoverageToColorLocationNV, fn); }},
    {"vkCmdSetCullMode", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCullMode, fn); }},
    {"vkCmdSetCullModeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetCullModeEXT, fn); }},
    {"vkCmdSetDepthBias", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthBias, fn); }},
    {"vkCmdSetDepthBias2EXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthBias2EXT, fn); }},
    {"vkCmdSetDepthBiasEnable", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthBiasEnable, fn); }},
    {"vkCmdSetDepthBiasEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthBiasEnableEXT, fn); }},
    {"vkCmdSetDepthBounds", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthBounds, fn); }},
    {"vkCmdSetDepthBoundsTestEnable", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthBoundsTestEnable, fn); }},
    {"vkCmdSetDepthBoundsTestEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthBoundsTestEnableEXT, fn); }},
    {"vkCmdSetDepthClampEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthClampEnableEXT, fn); }},
    {"vkCmdSetDepthClampRangeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthClampRangeEXT, fn); }},
    {"vkCmdSetDepthClipEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthClipEnableEXT, fn); }},
    {"vkCmdSetDepthClipNegativeOneToOneEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthClipNegativeOneToOneEXT, fn); }},
    {"vkCmdSetDepthCompareOp", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthCompareOp, fn); }},
    {"vkCmdSetDepthCompareOpEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthCompareOpEXT, fn); }},
    {"vkCmdSetDepthTestEnable", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthTestEnable, fn); }},
    {"vkCmdSetDepthTestEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthTestEnableEXT, fn); }},
    {"vkCmdSetDepthWriteEnable", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthWriteEnable, fn); }},
    {"vkCmdSetDepthWriteEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDepthWriteEnableEXT, fn); }},
    {"vkCmdSetDescriptorBufferOffsets2EXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDescriptorBufferOffsets2EXT, fn); }},
    {"vkCmdSetDescriptorBufferOffsetsEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDescriptorBufferOffsetsEXT, fn); }},
    {"vkCmdSetDeviceMask", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetDeviceMask, fn); }},
    {"vkCmdSetEvent", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetEvent, fn); }},
    {"vkCmdSetEvent2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetEvent2, fn); }},
    {"vkCmdSetEvent2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetEvent2KHR, fn); }},
    {"vkCmdSetExtraPrimitiveOverestimationSizeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetExtraPrimitiveOverestimationSizeEXT, fn); }},
    {"vkCmdSetFragmentShadingRateKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetFragmentShadingRateKHR, fn); }},
    {"vkCmdSetFrontFace", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetFrontFace, fn); }},
    {"vkCmdSetFrontFaceEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetFrontFaceEXT, fn); }},
    {"vkCmdSetLineRasterizationModeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLineRasterizationModeEXT, fn); }},
    {"vkCmdSetLineStipple", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLineStipple, fn); }},
    {"vkCmdSetLineStippleEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLineStippleEXT, fn); }},
    {"vkCmdSetLineStippleEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLineStippleEnableEXT, fn); }},
    {"vkCmdSetLineStippleKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLineStippleKHR, fn); }},
    {"vkCmdSetLineWidth", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLineWidth, fn); }},
    {"vkCmdSetLogicOpEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLogicOpEXT, fn); }},
    {"vkCmdSetLogicOpEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetLogicOpEnableEXT, fn); }},
    {"vkCmdSetPatchControlPointsEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetPatchControlPointsEXT, fn); }},
    {"vkCmdSetPolygonModeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetPolygonModeEXT, fn); }},
    {"vkCmdSetPrimitiveRestartEnable", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetPrimitiveRestartEnable, fn); }},
    {"vkCmdSetPrimitiveRestartEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetPrimitiveRestartEnableEXT, fn); }},
    {"vkCmdSetPrimitiveTopology", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetPrimitiveTopology, fn); }},
    {"vkCmdSetPrimitiveTopologyEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetPrimitiveTopologyEXT, fn); }},
    {"vkCmdSetProvokingVertexModeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetProvokingVertexModeEXT, fn); }},
    {"vkCmdSetRasterizationSamplesEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetRasterizationSamplesEXT, fn); }},
    {"vkCmdSetRasterizationStreamEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetRasterizationStreamEXT, fn); }},
    {"vkCmdSetRasterizerDiscardEnable", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetRasterizerDiscardEnable, fn); }},
    {"vkCmdSetRasterizerDiscardEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetRasterizerDiscardEnableEXT, fn); }},
    {"vkCmdSetRenderingAttachmentLocations", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetRenderingAttachmentLocations, fn); }},
    {"vkCmdSetRenderingInputAttachmentIndices", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetRenderingInputAttachmentIndices, fn); }},
    {"vkCmdSetRepresentativeFragmentTestEnableNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetRepresentativeFragmentTestEnableNV, fn); }},
    {"vkCmdSetSampleLocationsEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetSampleLocationsEXT, fn); }},
    {"vkCmdSetSampleLocationsEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetSampleLocationsEnableEXT, fn); }},
    {"vkCmdSetSampleMaskEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetSampleMaskEXT, fn); }},
    {"vkCmdSetScissor", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetScissor, fn); }},
    {"vkCmdSetScissorWithCount", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetScissorWithCount, fn); }},
    {"vkCmdSetScissorWithCountEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetScissorWithCountEXT, fn); }},
    {"vkCmdSetShadingRateImageEnableNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetShadingRateImageEnableNV, fn); }},
    {"vkCmdSetStencilCompareMask", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetStencilCompareMask, fn); }},
    {"vkCmdSetStencilOp", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetStencilOp, fn); }},
    {"vkCmdSetStencilOpEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetStencilOpEXT, fn); }},
    {"vkCmdSetStencilReference", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetStencilReference, fn); }},
    {"vkCmdSetStencilTestEnable", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetStencilTestEnable, fn); }},
    {"vkCmdSetStencilTestEnableEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetStencilTestEnableEXT, fn); }},
    {"vkCmdSetStencilWriteMask", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetStencilWriteMask, fn); }},
    {"vkCmdSetTessellationDomainOriginEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetTessellationDomainOriginEXT, fn); }},
    {"vkCmdSetVertexInputEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetVertexInputEXT, fn); }},
    {"vkCmdSetViewport", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetViewport, fn); }},
    {"vkCmdSetViewportSwizzleNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetViewportSwizzleNV, fn); }},
    {"vkCmdSetViewportWScalingEnableNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetViewportWScalingEnableNV, fn); }},
    {"vkCmdSetViewportWithCount", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetViewportWithCount, fn); }},
    {"vkCmdSetViewportWithCountEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdSetViewportWithCountEXT, fn); }},
    {"vkCmdUpdateBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdUpdateBuffer, fn); }},
    {"vkCmdWaitEvents", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWaitEvents, fn); }},
    {"vkCmdWaitEvents2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWaitEvents2, fn); }},
    {"vkCmdWaitEvents2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWaitEvents2KHR, fn); }},
    {"vkCmdWriteBufferMarker2AMD", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWriteBufferMarker2AMD, fn); }},
    {"vkCmdWriteBufferMarkerAMD", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWriteBufferMarkerAMD, fn); }},
    {"vkCmdWriteTimestamp", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWriteTimestamp, fn); }},
    {"vkCmdWriteTimestamp2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWriteTimestamp2, fn); }},
    {"vkCmdWriteTimestamp2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCmdWriteTimestamp2KHR, fn); }},
    {"vkCopyMemoryToImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCopyMemoryToImage, fn); }},
    {"vkCopyMemoryToImageEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCopyMemoryToImageEXT, fn); }},
    {"vkCreateBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateBuffer, fn); }},
    {"vkCreateBufferView", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateBufferView, fn); }},
    {"vkCreateCommandPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateCommandPool, fn); }},
    {"vkCreateComputePipelines", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateComputePipelines, fn); }},
    {"vkCreateCuFunctionNVX", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateCuFunctionNVX, fn); }},
    {"vkCreateDescriptorPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateDescriptorPool, fn); }},
    {"vkCreateDescriptorSetLayout", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateDescriptorSetLayout, fn); }},
    {"vkCreateDescriptorUpdateTemplate", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateDescriptorUpdateTemplate, fn); }},
    {"vkCreateDescriptorUpdateTemplateKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateDescriptorUpdateTemplateKHR, fn); }},
    {"vkCreateEvent", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateEvent, fn); }},
    {"vkCreateFence", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateFence, fn); }},
    {"vkCreateFramebuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateFramebuffer, fn); }},
    {"vkCreateGraphicsPipelines", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateGraphicsPipelines, fn); }},
    {"vkCreateImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateImage, fn); }},
    {"vkCreateImageView", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateImageView, fn); }},
    {"vkCreateInstance", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateInstance, fn); }},
    {"vkCreatePipelineCache", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreatePipelineCache, fn); }},
    {"vkCreatePipelineLayout", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreatePipelineLayout, fn); }},
    {"vkCreatePrivateDataSlot", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreatePrivateDataSlot, fn); }},
    {"vkCreateQueryPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateQueryPool, fn); }},
    {"vkCreateRenderPass", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateRenderPass, fn); }},
    {"vkCreateRenderPass2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateRenderPass2, fn); }},
    {"vkCreateRenderPass2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateRenderPass2KHR, fn); }},
    {"vkCreateSampler", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateSampler, fn); }},
    {"vkCreateSamplerYcbcrConversion", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateSamplerYcbcrConversion, fn); }},
    {"vkCreateSemaphore", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateSemaphore, fn); }},
    {"vkCreateSwapchainKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateSwapchainKHR, fn); }},
    {"vkCreateWaylandSurfaceKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateWaylandSurfaceKHR, fn); }},
    {"vkCreateXcbSurfaceKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateXcbSurfaceKHR, fn); }},
    {"vkCreateXlibSurfaceKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkCreateXlibSurfaceKHR, fn); }},
    {"vkDebugReportMessageEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDebugReportMessageEXT, fn); }},
    {"vkDestroyBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyBuffer, fn); }},
    {"vkDestroyBufferView", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyBufferView, fn); }},
    {"vkDestroyCommandPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyCommandPool, fn); }},
    {"vkDestroyCuFunctionNVX", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyCuFunctionNVX, fn); }},
    {"vkDestroyCuModuleNVX", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyCuModuleNVX, fn); }},
    {"vkDestroyDataGraphPipelineSessionARM", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyDataGraphPipelineSessionARM, fn); }},
    {"vkDestroyDebugUtilsMessengerEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyDebugUtilsMessengerEXT, fn); }},
    {"vkDestroyDescriptorPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyDescriptorPool, fn); }},
    {"vkDestroyDescriptorSetLayout", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyDescriptorSetLayout, fn); }},
    {"vkDestroyDescriptorUpdateTemplate", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyDescriptorUpdateTemplate, fn); }},
    {"vkDestroyDescriptorUpdateTemplateKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyDescriptorUpdateTemplateKHR, fn); }},
    {"vkDestroyDevice", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyDevice, fn); }},
    {"vkDestroyEvent", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyEvent, fn); }},
    {"vkDestroyExternalComputeQueueNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyExternalComputeQueueNV, fn); }},
    {"vkDestroyFence", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyFence, fn); }},
    {"vkDestroyFramebuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyFramebuffer, fn); }},
    {"vkDestroyImage", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyImage, fn); }},
    {"vkDestroyImageView", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyImageView, fn); }},
    {"vkDestroyInstance", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyInstance, fn); }},
    {"vkDestroyPipeline", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyPipeline, fn); }},
    {"vkDestroyPipelineCache", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyPipelineCache, fn); }},
    {"vkDestroyPipelineLayout", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyPipelineLayout, fn); }},
    {"vkDestroyPrivateDataSlot", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyPrivateDataSlot, fn); }},
    {"vkDestroyQueryPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyQueryPool, fn); }},
    {"vkDestroyRenderPass", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyRenderPass, fn); }},
    {"vkDestroySampler", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroySampler, fn); }},
    {"vkDestroySamplerYcbcrConversion", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroySamplerYcbcrConversion, fn); }},
    {"vkDestroySemaphore", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroySemaphore, fn); }},
    {"vkDestroyShaderEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyShaderEXT, fn); }},
    {"vkDestroyShaderModule", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyShaderModule, fn); }},
    {"vkDestroySurfaceKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroySurfaceKHR, fn); }},
    {"vkDestroySwapchainKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroySwapchainKHR, fn); }},
    {"vkDestroyTensorARM", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyTensorARM, fn); }},
    {"vkDestroyTensorViewARM", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDestroyTensorViewARM, fn); }},
    {"vkDeviceWaitIdle", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkDeviceWaitIdle, fn); }},
    {"vkEndCommandBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEndCommandBuffer, fn); }},
    {"vkEnumerateDeviceExtensionProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumerateDeviceExtensionProperties, fn); }},
    {"vkEnumerateDeviceLayerProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumerateDeviceLayerProperties, fn); }},
    {"vkEnumerateInstanceExtensionProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumerateInstanceExtensionProperties, fn); }},
    {"vkEnumerateInstanceLayerProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumerateInstanceLayerProperties, fn); }},
    {"vkEnumerateInstanceVersion", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumerateInstanceVersion, fn); }},
    {"vkEnumeratePhysicalDeviceGroups", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumeratePhysicalDeviceGroups, fn); }},
    {"vkEnumeratePhysicalDeviceGroupsKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumeratePhysicalDeviceGroupsKHR, fn); }},
    {"vkEnumeratePhysicalDevices", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkEnumeratePhysicalDevices, fn); }},
    {"vkFlushMappedMemoryRanges", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkFlushMappedMemoryRanges, fn); }},
    {"vkFreeDescriptorSets", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkFreeDescriptorSets, fn); }},
    {"vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT, fn); }},
    {"vkGetBufferDeviceAddress", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferDeviceAddress, fn); }},
    {"vkGetBufferDeviceAddressKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferDeviceAddressKHR, fn); }},
    {"vkGetBufferMemoryRequirements", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferMemoryRequirements, fn); }},
    {"vkGetBufferMemoryRequirements2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferMemoryRequirements2, fn); }},
    {"vkGetBufferMemoryRequirements2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferMemoryRequirements2KHR, fn); }},
    {"vkGetBufferOpaqueCaptureAddress", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferOpaqueCaptureAddress, fn); }},
    {"vkGetBufferOpaqueCaptureAddressKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferOpaqueCaptureAddressKHR, fn); }},
    {"vkGetBufferOpaqueCaptureDescriptorDataEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetBufferOpaqueCaptureDescriptorDataEXT, fn); }},
    {"vkGetCalibratedTimestampsEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetCalibratedTimestampsEXT, fn); }},
    {"vkGetCalibratedTimestampsKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetCalibratedTimestampsKHR, fn); }},
    {"vkGetDescriptorEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDescriptorEXT, fn); }},
    {"vkGetDescriptorSetLayoutBindingOffsetEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDescriptorSetLayoutBindingOffsetEXT, fn); }},
    {"vkGetDescriptorSetLayoutSizeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDescriptorSetLayoutSizeEXT, fn); }},
    {"vkGetDescriptorSetLayoutSupport", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDescriptorSetLayoutSupport, fn); }},
    {"vkGetDescriptorSetLayoutSupportKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDescriptorSetLayoutSupportKHR, fn); }},
    {"vkGetDeviceBufferMemoryRequirements", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceBufferMemoryRequirements, fn); }},
    {"vkGetDeviceBufferMemoryRequirementsKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceBufferMemoryRequirementsKHR, fn); }},
    {"vkGetDeviceGroupPeerMemoryFeatures", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceGroupPeerMemoryFeatures, fn); }},
    {"vkGetDeviceGroupPresentCapabilitiesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceGroupPresentCapabilitiesKHR, fn); }},
    {"vkGetDeviceGroupSurfacePresentModesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceGroupSurfacePresentModesKHR, fn); }},
    {"vkGetDeviceImageMemoryRequirements", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceImageMemoryRequirements, fn); }},
    {"vkGetDeviceImageMemoryRequirementsKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceImageMemoryRequirementsKHR, fn); }},
    {"vkGetDeviceImageSubresourceLayout", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceImageSubresourceLayout, fn); }},
    {"vkGetDeviceImageSubresourceLayoutKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceImageSubresourceLayoutKHR, fn); }},
    {"vkGetDeviceMemoryCommitment", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceMemoryCommitment, fn); }},
    {"vkGetDeviceMemoryOpaqueCaptureAddress", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceMemoryOpaqueCaptureAddress, fn); }},
    {"vkGetDeviceMemoryOpaqueCaptureAddressKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceMemoryOpaqueCaptureAddressKHR, fn); }},
    {"vkGetDeviceQueue2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetDeviceQueue2, fn); }},
    {"vkGetEventStatus", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetEventStatus, fn); }},
    {"vkGetFenceFdKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetFenceFdKHR, fn); }},
    {"vkGetFenceStatus", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetFenceStatus, fn); }},
    {"vkGetImageMemoryRequirements", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageMemoryRequirements, fn); }},
    {"vkGetImageMemoryRequirements2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageMemoryRequirements2, fn); }},
    {"vkGetImageMemoryRequirements2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageMemoryRequirements2KHR, fn); }},
    {"vkGetImageOpaqueCaptureDescriptorDataEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageOpaqueCaptureDescriptorDataEXT, fn); }},
    {"vkGetImageSparseMemoryRequirements", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageSparseMemoryRequirements, fn); }},
    {"vkGetImageSubresourceLayout", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageSubresourceLayout, fn); }},
    {"vkGetImageSubresourceLayout2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageSubresourceLayout2, fn); }},
    {"vkGetImageSubresourceLayout2EXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageSubresourceLayout2EXT, fn); }},
    {"vkGetImageSubresourceLayout2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageSubresourceLayout2KHR, fn); }},
    {"vkGetImageViewAddressNVX", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageViewAddressNVX, fn); }},
    {"vkGetImageViewHandleNVX", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageViewHandleNVX, fn); }},
    {"vkGetImageViewOpaqueCaptureDescriptorDataEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetImageViewOpaqueCaptureDescriptorDataEXT, fn); }},
    {"vkGetMemoryFdKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetMemoryFdKHR, fn); }},
    {"vkGetMemoryFdPropertiesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetMemoryFdPropertiesKHR, fn); }},
    {"vkGetMemoryHostPointerPropertiesEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetMemoryHostPointerPropertiesEXT, fn); }},
    {"vkGetPhysicalDeviceCalibrateableTimeDomainsEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT, fn); }},
    {"vkGetPhysicalDeviceCalibrateableTimeDomainsKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR, fn); }},
    {"vkGetPhysicalDeviceDescriptorSizeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceDescriptorSizeEXT, fn); }},
    {"vkGetPhysicalDeviceExternalBufferProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceExternalBufferProperties, fn); }},
    {"vkGetPhysicalDeviceExternalFenceProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceExternalFenceProperties, fn); }},
    {"vkGetPhysicalDeviceExternalSemaphoreProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceExternalSemaphoreProperties, fn); }},
    {"vkGetPhysicalDeviceFeatures", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceFeatures, fn); }},
    {"vkGetPhysicalDeviceFeatures2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceFeatures2, fn); }},
    {"vkGetPhysicalDeviceFeatures2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceFeatures2KHR, fn); }},
    {"vkGetPhysicalDeviceFormatProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceFormatProperties, fn); }},
    {"vkGetPhysicalDeviceFormatProperties2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceFormatProperties2, fn); }},
    {"vkGetPhysicalDeviceFormatProperties2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceFormatProperties2KHR, fn); }},
    {"vkGetPhysicalDeviceImageFormatProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceImageFormatProperties, fn); }},
    {"vkGetPhysicalDeviceImageFormatProperties2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceImageFormatProperties2, fn); }},
    {"vkGetPhysicalDeviceImageFormatProperties2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceImageFormatProperties2KHR, fn); }},
    {"vkGetPhysicalDeviceMemoryProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceMemoryProperties, fn); }},
    {"vkGetPhysicalDeviceMemoryProperties2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceMemoryProperties2, fn); }},
    {"vkGetPhysicalDeviceMemoryProperties2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceMemoryProperties2KHR, fn); }},
    {"vkGetPhysicalDeviceMultisamplePropertiesEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceMultisamplePropertiesEXT, fn); }},
    {"vkGetPhysicalDevicePresentRectanglesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDevicePresentRectanglesKHR, fn); }},
    {"vkGetPhysicalDeviceProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceProperties, fn); }},
    {"vkGetPhysicalDeviceProperties2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceProperties2, fn); }},
    {"vkGetPhysicalDeviceProperties2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceProperties2KHR, fn); }},
    {"vkGetPhysicalDeviceQueueFamilyProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceQueueFamilyProperties, fn); }},
    {"vkGetPhysicalDeviceQueueFamilyProperties2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceQueueFamilyProperties2, fn); }},
    {"vkGetPhysicalDeviceQueueFamilyProperties2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceQueueFamilyProperties2KHR, fn); }},
    {"vkGetPhysicalDeviceSparseImageFormatProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceSparseImageFormatProperties, fn); }},
    {"vkGetPhysicalDeviceSurfaceCapabilities2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceSurfaceCapabilities2KHR, fn); }},
    {"vkGetPhysicalDeviceSurfaceCapabilitiesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceSurfaceCapabilitiesKHR, fn); }},
    {"vkGetPhysicalDeviceSurfaceFormats2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceSurfaceFormats2KHR, fn); }},
    {"vkGetPhysicalDeviceSurfaceFormatsKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceSurfaceFormatsKHR, fn); }},
    {"vkGetPhysicalDeviceSurfacePresentModesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceSurfacePresentModesKHR, fn); }},
    {"vkGetPhysicalDeviceSurfaceSupportKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceSurfaceSupportKHR, fn); }},
    {"vkGetPhysicalDeviceToolProperties", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceToolProperties, fn); }},
    {"vkGetPhysicalDeviceToolPropertiesEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceToolPropertiesEXT, fn); }},
    {"vkGetPhysicalDeviceWaylandPresentationSupportKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPhysicalDeviceWaylandPresentationSupportKHR, fn); }},
    {"vkGetPrivateData", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetPrivateData, fn); }},
    {"vkGetQueryPoolResults", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetQueryPoolResults, fn); }},
    {"vkGetRenderAreaGranularity", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetRenderAreaGranularity, fn); }},
    {"vkGetRenderingAreaGranularity", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetRenderingAreaGranularity, fn); }},
    {"vkGetRenderingAreaGranularityKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetRenderingAreaGranularityKHR, fn); }},
    {"vkGetSamplerOpaqueCaptureDescriptorDataEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetSamplerOpaqueCaptureDescriptorDataEXT, fn); }},
    {"vkGetSemaphoreCounterValue", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetSemaphoreCounterValue, fn); }},
    {"vkGetSemaphoreCounterValueKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetSemaphoreCounterValueKHR, fn); }},
    {"vkGetSemaphoreFdKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetSemaphoreFdKHR, fn); }},
    {"vkGetShaderModuleCreateInfoIdentifierEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetShaderModuleCreateInfoIdentifierEXT, fn); }},
    {"vkGetShaderModuleIdentifierEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetShaderModuleIdentifierEXT, fn); }},
    {"vkGetSwapchainImagesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetSwapchainImagesKHR, fn); }},
    {"vkGetSwapchainTimingPropertiesEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkGetSwapchainTimingPropertiesEXT, fn); }},
    {"vkImportFenceFdKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkImportFenceFdKHR, fn); }},
    {"vkImportSemaphoreFdKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkImportSemaphoreFdKHR, fn); }},
    {"vkInvalidateMappedMemoryRanges", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkInvalidateMappedMemoryRanges, fn); }},
    {"vkLatencySleepNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkLatencySleepNV, fn); }},
    {"vkMapMemory2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkMapMemory2, fn); }},
    {"vkMapMemory2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkMapMemory2KHR, fn); }},
    {"vkMergePipelineCaches", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkMergePipelineCaches, fn); }},
    {"vkQueueBeginDebugUtilsLabelEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueBeginDebugUtilsLabelEXT, fn); }},
    {"vkQueueEndDebugUtilsLabelEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueEndDebugUtilsLabelEXT, fn); }},
    {"vkQueueInsertDebugUtilsLabelEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueInsertDebugUtilsLabelEXT, fn); }},
    {"vkQueueNotifyOutOfBandNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueNotifyOutOfBandNV, fn); }},
    {"vkQueuePresentKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueuePresentKHR, fn); }},
    {"vkQueueSubmit", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueSubmit, fn); }},
    {"vkQueueSubmit2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueSubmit2, fn); }},
    {"vkQueueSubmit2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueSubmit2KHR, fn); }},
    {"vkQueueWaitIdle", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkQueueWaitIdle, fn); }},
    {"vkRegisterCustomBorderColorEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkRegisterCustomBorderColorEXT, fn); }},
    {"vkReleaseSwapchainImagesEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkReleaseSwapchainImagesEXT, fn); }},
    {"vkReleaseSwapchainImagesKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkReleaseSwapchainImagesKHR, fn); }},
    {"vkResetCommandBuffer", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkResetCommandBuffer, fn); }},
    {"vkResetCommandPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkResetCommandPool, fn); }},
    {"vkResetDescriptorPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkResetDescriptorPool, fn); }},
    {"vkResetEvent", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkResetEvent, fn); }},
    {"vkResetFences", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkResetFences, fn); }},
    {"vkResetQueryPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkResetQueryPool, fn); }},
    {"vkSetDebugUtilsObjectNameEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSetDebugUtilsObjectNameEXT, fn); }},
    {"vkSetDeviceMemoryPriorityEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSetDeviceMemoryPriorityEXT, fn); }},
    {"vkSetEvent", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSetEvent, fn); }},
    {"vkSetLatencyMarkerNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSetLatencyMarkerNV, fn); }},
    {"vkSetLatencySleepModeNV", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSetLatencySleepModeNV, fn); }},
    {"vkSetPrivateData", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSetPrivateData, fn); }},
    {"vkSetSwapchainPresentTimingQueueSizeEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSetSwapchainPresentTimingQueueSizeEXT, fn); }},
    {"vkSignalSemaphore", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSignalSemaphore, fn); }},
    {"vkSignalSemaphoreKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkSignalSemaphoreKHR, fn); }},
    {"vkTransitionImageLayout", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkTransitionImageLayout, fn); }},
    {"vkTransitionImageLayoutEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkTransitionImageLayoutEXT, fn); }},
    {"vkTrimCommandPool", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkTrimCommandPool, fn); }},
    {"vkTrimCommandPoolKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkTrimCommandPoolKHR, fn); }},
    {"vkUnmapMemory", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkUnmapMemory, fn); }},
    {"vkUnmapMemory2", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkUnmapMemory2, fn); }},
    {"vkUnmapMemory2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkUnmapMemory2KHR, fn); }},
    {"vkUnregisterCustomBorderColorEXT", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkUnregisterCustomBorderColorEXT, fn); }},
    {"vkUpdateDescriptorSetWithTemplate", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkUpdateDescriptorSetWithTemplate, fn); }},
    {"vkUpdateDescriptorSetWithTemplateKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkUpdateDescriptorSetWithTemplateKHR, fn); }},
    {"vkWaitForFences", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkWaitForFences, fn); }},
    {"vkWaitForPresent2KHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkWaitForPresent2KHR, fn); }},
    {"vkWaitForPresentKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkWaitForPresentKHR, fn); }},
    {"vkWaitSemaphores", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkWaitSemaphores, fn); }},
    {"vkWaitSemaphoresKHR", [](PFN_vkVoidFunction fn) { RememberOnce(fexldr_ptr_libvulkan_vkWaitSemaphoresKHR, fn); }},
  };
  if (fn) {
    if (auto it = slots.find(name); it != slots.end()) {
      it->second(fn);
    }
  }
  return fn;
}

#endif

EXPORTS(libvulkan)
