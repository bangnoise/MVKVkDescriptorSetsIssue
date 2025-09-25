//
//  main.cpp
//  VkDescriptorSets
//
//  Created by Derivative on 15/09/2025.
//

#include <iostream>
#include <fstream>
#include <array>
#include <vector>
#include <map>
#include <vulkan/vulkan.hpp>
#include <thread>

class App {
public:
	~App();
	void init();
	void createDescriptorPool();
	void createOperation(const std::string &name, bool usePushDescriptors, uint32_t expected);
	void recordCommandBuffer();
	void submitAndWait();
	void checkResults();
private:
	struct BufferPair {
		void						create(const vk::Device &device, const vk::PhysicalDeviceMemoryProperties &physicalDeviceMemoryProperties, vk::BufferUsageFlags usage, vk::DeviceSize size);
		void						store(const vk::Device &device, uint32_t offset, uint32_t value, uint32_t count);
		void						destroy(const vk::Device &device);
		vk::Buffer					buffer;
		vk::DeviceMemory			memory;
	};
	struct Operation {
		void						createAndFillBuffers(const vk::Device &device, const vk::PhysicalDeviceMemoryProperties &physicalDeviceMemoryProperties);
		void						createLayoutAndPipeline(const vk::Device &device, const vk::DescriptorPool &descriptorPool, const std::string &name, bool usePushDescriptors);
		void						record(const vk::CommandBuffer &commandBuffer);
		void						checkResults(const vk::Device &device);
		void						destroy(const vk::Device &device);
		std::array<BufferPair, 2>	storageBuffers;
		BufferPair					uniformBuffer;
		vk::Pipeline				pipeline;
		vk::DescriptorSetLayout		descriptorSetLayout;
		vk::DescriptorSet			descriptorSet;
		vk::PipelineLayout			pipelineLayout;
		uint32_t					expectedResult = 0;
	private:
		struct WriteDescriptors {
			std::array<vk::DescriptorBufferInfo, 3>	descriptorBufferInfos;
			std::array<vk::WriteDescriptorSet, 3>	writeDescriptorSets;
		};
		WriteDescriptors			getWriteDescriptors();
		void						createDescriptorSetLayout(const vk::Device &device, bool usePushDescriptors);
		void						createDescriptorSet(const vk::Device &device, const vk::DescriptorPool &descriptorPool);
		void						createPipeline(const vk::Device &device, const std::string &name);
		vk::ShaderModule			createShader(const vk::Device &device, const std::string &name);
	};
	static constexpr int										StorageBufferCount = 2;
	static constexpr int										StorageBufferEntryCount = 16;
	static constexpr int										StorageBufferSize = sizeof(uint32_t) * StorageBufferEntryCount;
	static constexpr int										UniformBufferSize = sizeof(uint32_t) * 2;
	vk::Semaphore												mySemaphore;
	std::map<std::string, Operation>							myOperations;
	vk::DescriptorPool											myDescriptorPool;
	vk::PhysicalDeviceMemoryProperties							myPhysicalDeviceMemoryProperties;
	vk::Queue													myComputeQueue;
	vk::CommandBuffer											myCommandBuffer;
	vk::CommandPool												myCommandPool;
	vk::Instance												myInstance;
	vk::Device													myDevice;
};

App::~App()
{
	if (myDevice)
	{
		for (auto &next : myOperations)
		{
			next.second.destroy(myDevice);
		}
		if (myDescriptorPool)
		{
			myDevice.destroy(myDescriptorPool);
		}
		if (myCommandPool)
		{
			myDevice.destroy(myCommandPool);
		}
		if (mySemaphore)
		{
			myDevice.destroy(mySemaphore);
		}
		myDevice.destroy();
	}
	if (myInstance)
	{
		myInstance.destroy();
	}
}

void App::init()
{
	vk::StructureChain<vk::InstanceCreateInfo> instanceCreateInfoChain;
	vk::ApplicationInfo applicationInfo;
	applicationInfo.apiVersion = VK_API_VERSION_1_4;
	auto& instanceCreateInfo = instanceCreateInfoChain.get<vk::InstanceCreateInfo>();
	instanceCreateInfo.setPApplicationInfo(&applicationInfo);
	myInstance = vk::createInstance(instanceCreateInfo);
	
	auto physicalDevices = myInstance.enumeratePhysicalDevices();
	
	if (physicalDevices.empty())
		throw std::runtime_error("no physical devices");
	
	auto physicalDevice = physicalDevices.front();
	
	auto queueProperties = physicalDevice.getQueueFamilyProperties();

	myPhysicalDeviceMemoryProperties = physicalDevice.getMemoryProperties2().memoryProperties;
		
	vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceTimelineSemaphoreFeatures> physicalDeviceFeaturesChain;
	
	physicalDevice.getFeatures2(&physicalDeviceFeaturesChain.get<vk::PhysicalDeviceFeatures2>());
		
	std::optional<uint32_t> queueFamilyIndex;
	auto queueFamilyProperties = physicalDevice.getQueueFamilyProperties();
	
	int tentativeQueueFamilyIndex = 0;
	for (const auto& family : queueFamilyProperties) {
		if (family.queueFlags & vk::QueueFlagBits::eCompute)
			queueFamilyIndex = tentativeQueueFamilyIndex;
		if (queueFamilyIndex.has_value())
			break;
		tentativeQueueFamilyIndex++;
	}
	
	if (!queueFamilyIndex.has_value())
		throw std::runtime_error("no suitable queue found");
	
	vk::DeviceQueueCreateInfo deviceQueueCreateInfo;
	std::array<float, 1> queuePriorities = {1.0};
	deviceQueueCreateInfo.setQueueCount(1);
	deviceQueueCreateInfo.setQueueFamilyIndex(queueFamilyIndex.value());
	deviceQueueCreateInfo.setQueuePriorities(queuePriorities);
	
	auto deviceCreateInfoChain = vk::StructureChain<vk::DeviceCreateInfo,
	vk::PhysicalDeviceFeatures2,
	vk::PhysicalDeviceTimelineSemaphoreFeatures>();
	
	if (!physicalDeviceFeaturesChain.get<vk::PhysicalDeviceTimelineSemaphoreFeatures>().timelineSemaphore)
	{
		throw std::runtime_error("no timeline semaphores");
	}
	
	auto& features2 = deviceCreateInfoChain.get<vk::PhysicalDeviceFeatures2>();
	auto& physicalDeviceFeatures = physicalDeviceFeaturesChain.get<vk::PhysicalDeviceFeatures2>();
	features2.features = physicalDeviceFeatures.features;
	
	vk::DeviceCreateInfo& deviceCreateInfo = deviceCreateInfoChain.get<vk::DeviceCreateInfo>();
	
	deviceCreateInfo.setPQueueCreateInfos(&deviceQueueCreateInfo);
	deviceCreateInfo.setQueueCreateInfoCount(1);
	
	myDevice = physicalDevices.front().createDevice(deviceCreateInfo);
	
	vk::CommandPoolCreateInfo commandPoolCreateInfo;
	commandPoolCreateInfo.setQueueFamilyIndex(queueFamilyIndex.value());
	
	myCommandPool = myDevice.createCommandPool(commandPoolCreateInfo);
	
	vk::CommandBufferAllocateInfo commandBufferAllocateInfo;
	commandBufferAllocateInfo.setCommandPool(myCommandPool);
	commandBufferAllocateInfo.setLevel(vk::CommandBufferLevel::ePrimary);
	commandBufferAllocateInfo.setCommandBufferCount(1);
	
	auto commandBuffers = myDevice.allocateCommandBuffers(commandBufferAllocateInfo);
	
	myCommandBuffer = commandBuffers[0];
	
	myComputeQueue = myDevice.getQueue(queueFamilyIndex.value(), 0);
	
	vk::StructureChain<vk::SemaphoreCreateInfo, vk::SemaphoreTypeCreateInfo> semaphoreCreateInfoChain;
	
	semaphoreCreateInfoChain.get<vk::SemaphoreTypeCreateInfo>().setSemaphoreType(vk::SemaphoreType::eTimeline);
	
	mySemaphore = myDevice.createSemaphore(semaphoreCreateInfoChain.get<vk::SemaphoreCreateInfo>());
}

void App::createDescriptorPool()
{
	std::array<vk::DescriptorPoolSize, 2> descriptorPoolSizes;
	
	descriptorPoolSizes[0].setType(vk::DescriptorType::eStorageBuffer);
	descriptorPoolSizes[0].setDescriptorCount(2);
	descriptorPoolSizes[1].setType(vk::DescriptorType::eUniformBuffer);
	descriptorPoolSizes[1].setDescriptorCount(1);
	
	vk::DescriptorPoolCreateInfo descriptorPoolCreateInfo;
	descriptorPoolCreateInfo.setMaxSets(2);
	descriptorPoolCreateInfo.setPoolSizes(descriptorPoolSizes);
	
	myDescriptorPool = myDevice.createDescriptorPool(descriptorPoolCreateInfo);
}

void App::createOperation(const std::string &name, bool usePushDescriptors, uint32_t expected)
{
	myOperations[name] = Operation();
	myOperations[name].createAndFillBuffers(myDevice, myPhysicalDeviceMemoryProperties);
	myOperations[name].createLayoutAndPipeline(myDevice, myDescriptorPool, name, usePushDescriptors);
	myOperations[name].expectedResult = expected;
}

void App::recordCommandBuffer()
{
	myCommandBuffer.reset();

	vk::CommandBufferBeginInfo commandBufferBeginInfo;
	myCommandBuffer.begin(commandBufferBeginInfo);
	
	for (auto &next : myOperations)
	{
		next.second.record(myCommandBuffer);
	}
	
	myCommandBuffer.end();
}

void App::submitAndWait()
{
	std::array<vk::SemaphoreSubmitInfo, 1> signalSemaphores;
	
	signalSemaphores[0].setValue(1);
	signalSemaphores[0].setSemaphore(mySemaphore);
	signalSemaphores[0].setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
	
	vk::SubmitInfo2 submitInfo;
	
	std::array<vk::CommandBufferSubmitInfo, 1> commandBufferSubmitInfo;
	commandBufferSubmitInfo[0].setCommandBuffer(myCommandBuffer);
	submitInfo.setSignalSemaphoreInfos(signalSemaphores);
	submitInfo.setCommandBufferInfos(commandBufferSubmitInfo);
	
	myComputeQueue.submit2(submitInfo);
	
	vk::SemaphoreWaitInfo semaphoreWaitInfo;
	std::array<uint64_t, 1> semaphoreWaitValues{1};
	std::array<vk::Semaphore, 1> waitSemaphores{mySemaphore};
	semaphoreWaitInfo.setValues(semaphoreWaitValues);
	semaphoreWaitInfo.setSemaphores(waitSemaphores);
	auto result = myDevice.waitSemaphores(semaphoreWaitInfo, 1000000000);
	if (result != vk::Result::eSuccess)
		throw std::runtime_error("couldn't wait");
}

void App::checkResults()
{
	for (auto &next : myOperations)
	{
		next.second.checkResults(myDevice);
	}
}

void App::BufferPair::create(const vk::Device &device, const vk::PhysicalDeviceMemoryProperties &physicalDeviceMemoryProperties, vk::BufferUsageFlags usage, vk::DeviceSize size)
{
	vk::BufferCreateInfo bufferCreateInfo;
	bufferCreateInfo.setSize(size);
	bufferCreateInfo.setUsage(usage);
	
	buffer = device.createBuffer(bufferCreateInfo);
	
	auto findMemoryType = [&physicalDeviceMemoryProperties](uint32_t memoryTypeBits, vk::MemoryPropertyFlags properties)
	{
		for (int i = 0; i < physicalDeviceMemoryProperties.memoryTypeCount; i++)
		{
			if (memoryTypeBits & (1 << i) && (physicalDeviceMemoryProperties.memoryTypes[i].propertyFlags & properties) ) {
				return i;
			}
		}
		throw std::runtime_error("failed to find memory type");
	};
	
	vk::BufferMemoryRequirementsInfo2 memoryRequirementsInfo;
	memoryRequirementsInfo.buffer = buffer;
	
	auto memoryRequirements = device.getBufferMemoryRequirements2(memoryRequirementsInfo);
	
	vk::MemoryAllocateInfo allocateInfo;
	allocateInfo.allocationSize = memoryRequirements.memoryRequirements.size;
	allocateInfo.memoryTypeIndex = findMemoryType(memoryRequirements.memoryRequirements.memoryTypeBits, vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
	
	memory = device.allocateMemory(allocateInfo);
	
	device.bindBufferMemory(buffer, memory, 0);
}

void App::BufferPair::destroy(const vk::Device &device)
{
	if (buffer)
	{
		device.destroy(buffer);
	}
	if (memory)
	{
		device.free(memory);
	}
}

void App::BufferPair::store(const vk::Device &device, uint32_t offset, uint32_t value, uint32_t count)
{
	void *data = device.mapMemory(memory, offset * sizeof(uint32_t), count * sizeof(uint32_t), vk::MemoryMapFlags());
	
	for (int i = 0; i < count; i++)
	{
		((uint32_t *)data)[i] = value;
	}

	device.unmapMemory(memory);
}


void App::Operation::destroy(const vk::Device &device)
{
	for (auto &next : storageBuffers)
	{
		next.destroy(device);
	}
	uniformBuffer.destroy(device);
	if (pipeline)
		device.destroy(pipeline);
	if (pipelineLayout)
		device.destroy(pipelineLayout);
	if (descriptorSetLayout)
		device.destroy(descriptorSetLayout);	
}

void App::Operation::createLayoutAndPipeline(const vk::Device &device, const vk::DescriptorPool &descriptorPool, const std::string &name, bool usePushDescriptors)
{
	createDescriptorSetLayout(device, usePushDescriptors);
	if (!usePushDescriptors)
		createDescriptorSet(device, descriptorPool);
	createPipeline(device, name);
}

void App::Operation::createAndFillBuffers(const vk::Device &device, const vk::PhysicalDeviceMemoryProperties &physicalDeviceMemoryProperties)
{
	for (auto &next : storageBuffers)
	{
		next.create(device, physicalDeviceMemoryProperties, vk::BufferUsageFlagBits::eStorageBuffer, StorageBufferSize);
	}
	storageBuffers[0].store(device, 0, 2, StorageBufferEntryCount);
	storageBuffers[1].store(device, 0, 0, StorageBufferEntryCount);
	uniformBuffer.create(device, physicalDeviceMemoryProperties, vk::BufferUsageFlagBits::eUniformBuffer, UniformBufferSize);
	uniformBuffer.store(device, 0, StorageBufferEntryCount, 1);
	uniformBuffer.store(device, 1, 4, 1);
}

void App::Operation::createDescriptorSetLayout(const vk::Device &device, bool usePushDescriptors)
{
	std::array<vk::DescriptorSetLayoutBinding, 3> layoutBindings;
		
	layoutBindings[0].setBinding(0);
	layoutBindings[0].setDescriptorCount(1);
	layoutBindings[0].setDescriptorType(vk::DescriptorType::eStorageBuffer);
	layoutBindings[0].setStageFlags(vk::ShaderStageFlagBits::eCompute);
	
	layoutBindings[1].setBinding(1);
	layoutBindings[1].setDescriptorCount(1);
	layoutBindings[1].setDescriptorType(vk::DescriptorType::eStorageBuffer);
	layoutBindings[1].setStageFlags(vk::ShaderStageFlagBits::eCompute);
	
	layoutBindings[2].setBinding(2);
	layoutBindings[2].setDescriptorCount(1);
	layoutBindings[2].setDescriptorType(vk::DescriptorType::eUniformBuffer);
	layoutBindings[2].setStageFlags(vk::ShaderStageFlagBits::eCompute);
	
	vk::DescriptorSetLayoutCreateInfo layoutCreateInfo;
	layoutCreateInfo.setBindings(layoutBindings);
	if (usePushDescriptors)
		layoutCreateInfo.setFlags(vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptor);
	
	descriptorSetLayout = device.createDescriptorSetLayout(layoutCreateInfo);
}

App::Operation::WriteDescriptors App::Operation::getWriteDescriptors()
{
	WriteDescriptors writeDescriptors;
	
	writeDescriptors.descriptorBufferInfos[0].setRange(StorageBufferSize);
	writeDescriptors.descriptorBufferInfos[0].setBuffer(storageBuffers[0].buffer);
	writeDescriptors.descriptorBufferInfos[1].setRange(StorageBufferSize);
	writeDescriptors.descriptorBufferInfos[1].setBuffer(storageBuffers[1].buffer);
	writeDescriptors.descriptorBufferInfos[2].setRange(UniformBufferSize);
	writeDescriptors.descriptorBufferInfos[2].setBuffer(uniformBuffer.buffer);
	
	
	writeDescriptors.writeDescriptorSets[0].setDstSet(descriptorSet);
	writeDescriptors.writeDescriptorSets[0].setDstBinding(0);
	writeDescriptors.writeDescriptorSets[0].setDescriptorType(vk::DescriptorType::eStorageBuffer);
	writeDescriptors.writeDescriptorSets[0].setDescriptorCount(1);
	writeDescriptors.writeDescriptorSets[0].setBufferInfo(writeDescriptors.descriptorBufferInfos[0]);
	
	writeDescriptors.writeDescriptorSets[1].setDstSet(descriptorSet);
	writeDescriptors.writeDescriptorSets[1].setDstBinding(1);
	writeDescriptors.writeDescriptorSets[1].setDescriptorType(vk::DescriptorType::eStorageBuffer);
	writeDescriptors.writeDescriptorSets[1].setDescriptorCount(1);
	writeDescriptors.writeDescriptorSets[1].setBufferInfo(writeDescriptors.descriptorBufferInfos[1]);
	
	writeDescriptors.writeDescriptorSets[2].setDstSet(descriptorSet);
	writeDescriptors.writeDescriptorSets[2].setDstBinding(2);
	writeDescriptors.writeDescriptorSets[2].setDescriptorType(vk::DescriptorType::eUniformBuffer);
	writeDescriptors.writeDescriptorSets[2].setDescriptorCount(1);
	writeDescriptors.writeDescriptorSets[2].setBufferInfo(writeDescriptors.descriptorBufferInfos[2]);
	
	return writeDescriptors;
}

void App::Operation::createDescriptorSet(const vk::Device &device, const vk::DescriptorPool &descriptorPool)
{
	vk::DescriptorSetAllocateInfo descriptorSetAllocateInfo;
	std::array<vk::DescriptorSetLayout, 1> layouts{ descriptorSetLayout };
	descriptorSetAllocateInfo.setSetLayouts(layouts);
	descriptorSetAllocateInfo.setDescriptorPool(descriptorPool);
	
	auto descriptorSets = device.allocateDescriptorSets(descriptorSetAllocateInfo);
	
	descriptorSet = descriptorSets[0];
	
	auto writeDescriptors = getWriteDescriptors();
	
	device.updateDescriptorSets(writeDescriptors.writeDescriptorSets, nullptr);
}

vk::ShaderModule App::Operation::createShader(const vk::Device &device, const std::string &filename)
{
	std::ifstream file(filename, std::ios::ate | std::ios::binary);

	if (!file.is_open())
		throw std::runtime_error("failed to open file!");

	size_t fileSize = (size_t) file.tellg();
	std::vector<char> buffer(fileSize);
	
	file.seekg(0);
	file.read(buffer.data(), fileSize);
	
	file.close();
	
	vk::ShaderModuleCreateInfo shaderCreateInfo;
	shaderCreateInfo.codeSize = buffer.size();
	shaderCreateInfo.pCode = reinterpret_cast<const uint32_t *>(buffer.data());
	
	return device.createShaderModule(shaderCreateInfo);
}

void App::Operation::createPipeline(const vk::Device &device, const std::string &name)
{
	auto shader = createShader(device, name);
	
	vk::ComputePipelineCreateInfo pipelineCreateInfo;

	pipelineCreateInfo.stage.setStage(vk::ShaderStageFlagBits::eCompute);
	pipelineCreateInfo.stage.setModule(shader);
	pipelineCreateInfo.stage.setPName("main");

	vk::PipelineLayoutCreateInfo pipelineLayoutCreateInfo;
	
	pipelineLayoutCreateInfo.setSetLayouts(descriptorSetLayout);
	
	pipelineLayout = device.createPipelineLayout(pipelineLayoutCreateInfo);
	
	pipelineCreateInfo.setLayout(pipelineLayout);
	
	auto pipelineResult = device.createComputePipeline(vk::PipelineCache(), pipelineCreateInfo);
	if (pipelineResult.result != vk::Result::eSuccess)
		throw std::runtime_error("couldn't create compute pipeline");
	
	pipeline = pipelineResult.value;
	
	device.destroy(shader);
}

void App::Operation::record(const vk::CommandBuffer &commandBuffer)
{
	commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	if (descriptorSet)
	{
		std::array<vk::DescriptorSet, 1> descriptorSets{descriptorSet};
		commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipelineLayout, 0, descriptorSets, nullptr);
	}
	else
	{
		auto writeDescriptors = getWriteDescriptors();
		commandBuffer.pushDescriptorSet(vk::PipelineBindPoint::eCompute, pipelineLayout, 0, writeDescriptors.writeDescriptorSets);
	}
	commandBuffer.dispatch(StorageBufferEntryCount, 1, 1);
}

void App::Operation::checkResults(const vk::Device &device)
{
	void *data = device.mapMemory(storageBuffers[1].memory, 0, StorageBufferSize, vk::MemoryMapFlags());
	
	std::cout << "expect " << std::to_string(expectedResult) << ":";
	for (int i = 0; i < StorageBufferEntryCount; i++)
	{
		std::cout << " " << std::to_string(((uint32_t *)data)[i]);
	}

	device.unmapMemory(storageBuffers[1].memory);
	
	std::cout << std::endl;
}

int main(int argc, const char * argv[]) {

	App app;
	
	app.init();

	app.createDescriptorPool();
	app.createOperation("a.spv", false, 4);
	app.createOperation("b.spv", true, 8);
	app.recordCommandBuffer();
	app.submitAndWait();
	app.checkResults();
	
//	std::this_thread::sleep_for(std::chrono::seconds(30));
	return 0;
}
